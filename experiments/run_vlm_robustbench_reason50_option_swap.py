#!/usr/bin/env python3
"""Letter-vs-concept test on sticky-MCQ items.

Swap the ground-truth option with the letter the unsteered model locked onto,
then rerun baseline + noisy_m_noisyσ|L27|g2|σ160.

If baseline still emits the old letter, the error is letter-sticky.
If it still emits the old concept (new letter), the error is concept-sticky.
If steer still emits A (or the old GT letter) after the swap, the intervention
is letter-directed rather than recovering the concept.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    get_layers,
    load_model,
    stable_seed,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    BINARY_AUGS,
    FAMILY,
    NOISE_AUGS,
    add_image_gaussian_noise,
    aug_family,
    dump,
    free_decode,
    prefill_hs,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

STEER = {"name": "noisy_m_noisyσ|L27|g2|σ160", "layer": 27, "gamma": 2.0, "sigma": 160.0}
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_option_swap"
)

# Swap GT letter with the letter the baseline locked onto in the all-aug run.
ITEMS = [
    {
        "index": 3001964,
        "role": "rescued",
        "swap": ("A", "D"),
        "note": "nature: competitive (A) vs predatory (D); baseline D×191, steer D→A",
    },
    {
        "index": 1697,
        "role": "rescued",
        "swap": ("A", "B"),
        "note": "function: separatist (A) vs clamping (B); baseline B×109 / D×56, steer →A",
    },
    {
        "index": 1001015,
        "role": "rescued_partial",
        "swap": ("A", "C"),
        "note": "phys rel: flying in sky (A) vs in the sea (C); baseline C×155",
    },
    {
        "index": 2001004,
        "role": "rescued_partial",
        "swap": ("D", "B"),
        "note": "phys rel: sheep in front (D) vs left (B); failures are B",
    },
    {
        "index": 833,
        "role": "hurt",
        "swap": ("A", "B"),
        "note": "nature: predation (A) already 100%; steer A→B / empty",
    },
    {
        "index": 1000305,
        "role": "hurt",
        "swap": ("B", "C"),
        "note": "phys prop: solution B vs same (C); steer B→C",
    },
]

PROBE_AUGS = [
    "frost",
    "fog",
    "gaussian_noise",
    "salt_pepper",
    "random_occlusion",
    "grid_mask",
    "hue_shift",
    "brightness_up",
    "motion_blur",
    "upsample",
]
PROBE_SEVS = [1, 3, 5]
PROBE_BINARY = ["invert", "flip_h"]


def permute_abcd(data: dict, perm: dict[str, str]) -> dict:
    """perm maps old_letter -> new_letter. Text at old moves to perm[old]."""
    texts = {L: data.get(L) for L in "ABCD"}
    new = dict(data)
    for old, new_L in perm.items():
        new[new_L] = texts[old]
    old_ans = str(data["answer"]).strip().upper()
    new["answer"] = perm[old_ans]
    return new


def swap_perm(a: str, b: str) -> dict[str, str]:
    perm = {L: L for L in "ABCD"}
    perm[a], perm[b] = b, a
    return perm


def option_texts(data: dict) -> dict[str, str]:
    out = {}
    for L in "ABCD":
        v = data.get(L, "")
        if v is not None and str(v).lower() not in ("nan", "none", ""):
            out[L] = str(v)
    return out


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add(
                (
                    int(r["severity"]),
                    r["aug"],
                    int(r["index"]),
                    r["config"],
                    r["variant"],
                )
            )
    return done


def build_work(full: bool):
    if full:
        severity_augs = NOISE_AUGS + sorted(
            a for a in vr_aug.SEVERITY_PARAMS if a not in NOISE_AUGS
        )
        binary = list(BINARY_AUGS)
        work = [(sev, a) for a in severity_augs for sev in [1, 2, 3, 4, 5]]
        work += [(0, a) for a in binary]
    else:
        work = [(sev, a) for a in PROBE_AUGS for sev in PROBE_SEVS]
        work += [(0, a) for a in PROBE_BINARY]
    work = [(0, "none")] + work
    return work


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by_item: dict = {}
    for r in rows:
        key = (r["index"], r["variant"], r["config"])
        by_item.setdefault(key, []).append(r)

    items = []
    for spec in ITEMS:
        idx = spec["index"]
        block = {"index": idx, "role": spec["role"], "swap": list(spec["swap"]), "variants": {}}
        for variant in ("original", "swap"):
            block["variants"][variant] = {}
            for cfg in ("baseline", STEER["name"]):
                rs = by_item.get((idx, variant, cfg), [])
                if not rs:
                    continue
                n = len(rs)
                letter_acc = sum(r["correct"] for r in rs) / n
                concept_acc = sum(r.get("concept_correct", False) for r in rs) / n
                pred_letter = {}
                pred_text = {}
                for r in rs:
                    pred_letter[r["pred"] or "∅"] = pred_letter.get(r["pred"] or "∅", 0) + 1
                    t = r.get("pred_text") or ""
                    pred_text[t] = pred_text.get(t, 0) + 1
                block["variants"][variant][cfg] = {
                    "n": n,
                    "letter_acc": round(letter_acc, 4),
                    "concept_acc": round(concept_acc, 4),
                    "pred_letter": pred_letter,
                    "pred_text": pred_text,
                    "answer_letter": rs[0]["answer"],
                    "gt_text": rs[0].get("gt_text"),
                }
        items.append(block)

    return {"n_rows": len(rows), "items": items}


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--full", action="store_true", help="all sev×aug like the original run")
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    work = build_work(args.full)
    configs = [
        {"name": "baseline", "layer": None, "gamma": 0.0, "sigma": None},
        STEER,
    ]
    layers = [STEER["layer"]]
    variants = ["original", "swap"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": "option-order swap on sticky MCQ items",
            "steer": STEER,
            "items": ITEMS,
            "full": bool(args.full),
            "n_work": len(work),
            "work": [{"severity": s, "aug": a} for s, a in work],
            "scoring": "free_decode",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    by_index = {int(r["index"]): r for r in dataset}
    missing = [s["index"] for s in ITEMS if s["index"] not in by_index]
    if missing:
        raise SystemExit(f"missing MMBench indices: {missing}")

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"items={len(ITEMS)} work={len(work)} variants={variants} resume={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for spec in ITEMS:
            mm_idx = spec["index"]
            data0 = by_index[mm_idx]
            cat = data0["category"]
            l2 = data0["L2-category"]
            orig_texts = option_texts(data0)
            orig_ans = str(data0["answer"]).strip().upper()
            gt_text = orig_texts.get(orig_ans, "")
            a, b = spec["swap"]
            perm = swap_perm(a, b)

            clean = data0["image"]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)

            for sev, aug_name in work:
                need = [
                    (variant, cfg)
                    for variant in variants
                    for cfg in configs
                    if (sev, aug_name, mm_idx, cfg["name"], variant) not in done
                ]
                if not need:
                    continue
                try:
                    if aug_name == "none":
                        corrupted = clean
                    else:
                        params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                        augmenter = make_augmenter(aug_name, params, args.aug_seed)
                        corrupted = augmenter([clean], 0)[0]
                except Exception as e:
                    print(f"  SKIP {aug_name} sev={sev}: {e}", flush=True)
                    continue

                for variant in variants:
                    vneed = [cfg for v, cfg in need if v == variant]
                    if not vneed:
                        continue
                    data_v = data0 if variant == "original" else permute_abcd(data0, perm)
                    prompt, _ = process_prompt_generic(data_v, ds_cfg, prompt_suffix)
                    texts_v = option_texts(data_v)
                    answer = str(data_v["answer"]).strip().upper()

                    hs_n = prefill_hs(model, processor, corrupted, prompt, layers)
                    corrupted_plus = add_image_gaussian_noise(
                        corrupted,
                        float(STEER["sigma"]),
                        stable_seed(
                            args.seed,
                            "extraσ",
                            mm_idx,
                            aug_name,
                            sev,
                            int(STEER["sigma"]),
                        ),
                    )
                    hs_np = prefill_hs(model, processor, corrupted_plus, prompt, layers)
                    vec = (hs_n[STEER["layer"]] - hs_np[STEER["layer"]]).contiguous()
                    del hs_n, hs_np

                    for cfg in vneed:
                        if cfg["name"] == "baseline":
                            text = free_decode(
                                model, processor, corrupted, prompt, args.max_new_tokens
                            )
                        else:
                            hk = MeanAddHook(vec, cfg["gamma"])
                            try:
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                text = free_decode(
                                    model,
                                    processor,
                                    corrupted,
                                    prompt,
                                    args.max_new_tokens,
                                )
                            finally:
                                hk.detach()
                        pred = extract_answer_letter(text)
                        pred_text = texts_v.get(pred, "") if pred else ""
                        rec = {
                            "index": mm_idx,
                            "role": spec["role"],
                            "variant": variant,
                            "swap": list(spec["swap"]),
                            "perm": perm if variant == "swap" else {L: L for L in "ABCD"},
                            "aug": aug_name,
                            "family": "none" if aug_name == "none" else aug_family(aug_name),
                            "severity": sev,
                            "config": cfg["name"],
                            "layer": cfg["layer"],
                            "gamma": cfg["gamma"],
                            "category": cat,
                            "l2": l2,
                            "answer": answer,
                            "orig_answer": orig_ans,
                            "gt_text": gt_text,
                            "options": texts_v,
                            "pred": pred,
                            "pred_text": pred_text,
                            "correct": bool(pred) and pred == answer,
                            "concept_correct": bool(pred_text) and pred_text == gt_text,
                            "response": text,
                            "prompt": prompt,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done.add((sev, aug_name, mm_idx, cfg["name"], variant))
                        n_run += 1
                    del vec
                    torch.cuda.empty_cache()

            dt = time.time() - t0
            print(
                f"  item {mm_idx} role={spec['role']} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                flush=True,
            )
            dump(args.out_dir / "summary.json", summarize(jsonl))

    summary = summarize(jsonl)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
