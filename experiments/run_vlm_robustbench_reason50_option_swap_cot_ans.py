#!/usr/bin/env python3
"""Option-swap + CDH-style CoT on the letter-sticky MMBench items.

Question: with v = h(x) − h(x+σ) at last-token L27, and a reason-then-<ans>
prompt, is steer still a fixed-letter preference (A), or a language-prior
remover (concept follows the image / swapped letter)?

Same 6 sticky items and probe augs as qwen25_mmbench_reason50_option_swap.
Score only the last <ans>...</ans> tag (missing tag = wrong).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
from run_vlm_robustbench_reason50_option_swap import (  # noqa: E402
    ITEMS,
    STEER,
    build_work,
    load_done,
    option_texts,
    permute_abcd,
    swap_perm,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    dump,
    free_decode,
    prefill_hs,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402
from run_cdh_bench_clear_minus_gauss_cot_ans import (  # noqa: E402
    ANS_RE,
    extract_ans_block,
    extract_letter,
)

OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_option_swap_cot_desc100w"
)

COT_SUFFIX = (
    "Look at the image and describe what you see, then answer the question "
    "above. Keep your description and reasoning to at most 100 words. "
    "Put your final answer in an <ans></ans> tag. "
    "The answer inside <ans> must be a single letter: A, B, C, or D.\n"
    "Format:\n<ans>A</ans>"
)
STEER_NAME = STEER["name"]


def parse_tagged_letter(text: str) -> tuple[str | None, bool]:
    inner, has = extract_ans_block(text)
    if not has:
        return None, False
    return extract_letter(inner) or extract_answer_letter(inner or ""), True


def pairwise_sticky(orig_rows: list[dict], swap_rows: list[dict]) -> dict:
    """Match orig vs swap on (aug, severity)."""
    by_o = {(r["aug"], int(r["severity"])): r for r in orig_rows}
    by_s = {(r["aug"], int(r["severity"])): r for r in swap_rows}
    keys = sorted(set(by_o) & set(by_s))
    n = 0
    same_letter = 0
    same_concept = 0
    letter_only = 0  # same letter, different concept
    concept_only = 0  # same concept, different letter
    both_a = 0
    orig_a = 0
    swap_a = 0
    for k in keys:
        o, s = by_o[k], by_s[k]
        if not o.get("pred") or not s.get("pred"):
            continue
        n += 1
        sl = o["pred"] == s["pred"]
        sc = bool(o.get("pred_text")) and o.get("pred_text") == s.get("pred_text")
        same_letter += int(sl)
        same_concept += int(sc)
        letter_only += int(sl and not sc)
        concept_only += int(sc and not sl)
        orig_a += int(o["pred"] == "A")
        swap_a += int(s["pred"] == "A")
        both_a += int(o["pred"] == "A" and s["pred"] == "A")
    return {
        "n_paired": n,
        "frac_same_letter": round(same_letter / n, 4) if n else None,
        "frac_same_concept": round(same_concept / n, 4) if n else None,
        "frac_letter_only": round(letter_only / n, 4) if n else None,
        "frac_concept_only": round(concept_only / n, 4) if n else None,
        "frac_orig_A": round(orig_a / n, 4) if n else None,
        "frac_swap_A": round(swap_a / n, 4) if n else None,
        "frac_both_A": round(both_a / n, 4) if n else None,
        "verdict": (
            "letter_sticky"
            if n and letter_only >= concept_only and (same_letter / n) >= 0.5
            else "concept_sticky"
            if n and concept_only > letter_only and (same_concept / n) >= 0.5
            else "mixed"
            if n
            else None
        ),
    }


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by_item: dict = {}
    for r in rows:
        by_item.setdefault((r["index"], r["variant"], r["config"]), []).append(r)

    items = []
    for spec in ITEMS:
        idx = spec["index"]
        block = {
            "index": idx,
            "role": spec["role"],
            "swap": list(spec["swap"]),
            "variants": {},
            "sticky": {},
        }
        for variant in ("original", "swap"):
            block["variants"][variant] = {}
            for cfg in ("baseline", STEER_NAME):
                rs = by_item.get((idx, variant, cfg), [])
                if not rs:
                    continue
                n = len(rs)
                pred_letter, pred_text = {}, {}
                for r in rs:
                    pred_letter[r["pred"] or "∅"] = pred_letter.get(r["pred"] or "∅", 0) + 1
                    t = r.get("pred_text") or ""
                    pred_text[t] = pred_text.get(t, 0) + 1
                block["variants"][variant][cfg] = {
                    "n": n,
                    "tag_rate": round(sum(r.get("has_tag", False) for r in rs) / n, 4),
                    "letter_acc": round(sum(r["correct"] for r in rs) / n, 4),
                    "concept_acc": round(
                        sum(r.get("concept_correct", False) for r in rs) / n, 4
                    ),
                    "mean_len": round(float(np.mean([r.get("n_chars", 0) for r in rs])), 1),
                    "pred_letter": pred_letter,
                    "pred_text": pred_text,
                    "answer_letter": rs[0]["answer"],
                    "gt_text": rs[0].get("gt_text"),
                }
        for cfg in ("baseline", STEER_NAME):
            o = by_item.get((idx, "original", cfg), [])
            s = by_item.get((idx, "swap", cfg), [])
            if o and s:
                block["sticky"][cfg] = pairwise_sticky(o, s)
        items.append(block)

    steer_verdicts = [it["sticky"].get(STEER_NAME, {}).get("verdict") for it in items]
    base_verdicts = [it["sticky"].get("baseline", {}).get("verdict") for it in items]
    return {
        "n_rows": len(rows),
        "steer": STEER,
        "prompt": "cot_desc100w",
        "n_letter_sticky_steer": sum(v == "letter_sticky" for v in steer_verdicts),
        "n_concept_sticky_steer": sum(v == "concept_sticky" for v in steer_verdicts),
        "n_mixed_steer": sum(v == "mixed" for v in steer_verdicts),
        "n_letter_sticky_base": sum(v == "letter_sticky" for v in base_verdicts),
        "n_concept_sticky_base": sum(v == "concept_sticky" for v in base_verdicts),
        "items": items,
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--full", action="store_true")
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=256)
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
    ds_cfg = DATASET_CONFIGS["mmbench"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": (
                "Describe-then-answer (≤100 words) + <ans>; v = h(x)−h(x+σ) last-token L27 γ2 σ160; "
                "option swap on sticky MMBench items. Score tagged letter only."
            ),
            "steer": STEER,
            "items": ITEMS,
            "full": bool(args.full),
            "n_work": len(work),
            "max_new_tokens": args.max_new_tokens,
            "cot_suffix": COT_SUFFIX,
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
    print(
        f"items={len(ITEMS)} work={len(work)} variants={variants} "
        f"tokens={args.max_new_tokens} resume={len(done)}",
        flush=True,
    )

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
                    prompt, _ = process_prompt_generic(data_v, ds_cfg, COT_SUFFIX)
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
                        pred, has_tag = parse_tagged_letter(text)
                        pred_text = texts_v.get(pred, "") if pred else ""
                        rec = {
                            "index": mm_idx,
                            "role": spec["role"],
                            "variant": variant,
                            "swap": list(spec["swap"]),
                            "aug": aug_name,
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
                            "has_tag": has_tag,
                            "correct": bool(pred) and pred == answer and has_tag,
                            "concept_correct": bool(pred_text) and pred_text == gt_text,
                            "n_chars": len(text or ""),
                            "response": text,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done.add((sev, aug_name, mm_idx, cfg["name"], variant))
                        n_run += 1
                    del vec
                    torch.cuda.empty_cache()

            dt = time.time() - t0
            print(
                f"  item {mm_idx} role={spec['role']} ran={n_run} "
                f"{n_run / max(dt, 1):.2f} cfg/s",
                flush=True,
            )
            dump(args.out_dir / "summary.json", summarize(jsonl))

    dump(args.out_dir / "summary.json", summarize(jsonl))
    print("ALL DONE", args.out_dir, flush=True)
    print(json.dumps(summarize(jsonl), indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
