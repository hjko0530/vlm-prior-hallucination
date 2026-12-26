#!/usr/bin/env python3
"""Steer item 48 at analysis L18 (0-index) vs L27, original + A↔D swap."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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
    add_image_gaussian_noise,
    free_decode,
    prefill_hs,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

INDEX = 3001964
GT_TEXT = "Competitive relationships"
SIGMA = 160.0
GAMMA = 2.0
# Recipe layer N attaches to layers[N-1]. Analysis "L18" = 0-index 18 = recipe 19.
STEERS = [
    {"name": "baseline", "layer": None, "gamma": 0.0},
    {"name": "L18_idx|g2|σ160", "layer": 19, "gamma": GAMMA, "note": "0-index L18 (Competitive aV·v peak)"},
    {"name": "L27|g2|σ160", "layer": 27, "gamma": GAMMA, "note": "current recipe (letter-A)"},
]
PROBE = [
    (0, "none"),
    (1, "frost"),
    (3, "frost"),
    (5, "frost"),
    (1, "fog"),
    (3, "fog"),
    (5, "fog"),
    (1, "gaussian_noise"),
    (3, "gaussian_noise"),
    (5, "gaussian_noise"),
    (1, "salt_pepper"),
    (3, "salt_pepper"),
    (5, "salt_pepper"),
    (1, "random_occlusion"),
    (3, "random_occlusion"),
    (5, "random_occlusion"),
    (1, "hue_shift"),
    (3, "hue_shift"),
    (5, "hue_shift"),
    (1, "brightness_up"),
    (3, "brightness_up"),
    (5, "brightness_up"),
    (1, "motion_blur"),
    (3, "motion_blur"),
    (5, "motion_blur"),
    (0, "invert"),
    (0, "flip_h"),
]
OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_mmbench_item48_steer_L18")
)


def permute_abcd(data: dict, a: str, b: str) -> dict:
    texts = {L: data.get(L) for L in "ABCD"}
    new = dict(data)
    new[a], new[b] = texts[b], texts[a]
    old = str(data["answer"]).strip().upper()
    if old == a:
        new["answer"] = b
    elif old == b:
        new["answer"] = a
    return new


def option_texts(data: dict) -> dict[str, str]:
    out = {}
    for L in "ABCD":
        v = data.get(L, "")
        if v is not None and str(v).lower() not in ("nan", "none", ""):
            out[L] = str(v)
    return out


def main():
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    OUT.mkdir(parents=True, exist_ok=True)

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading data...", flush=True)
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    data0 = next(r for r in ds if int(r["index"]) == INDEX)
    clean = data0["image"].convert("RGB")
    clean = resize_max(clean, 768)
    data_swap = permute_abcd(data0, "A", "D")

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    layers_needed = sorted({s["layer"] for s in STEERS if s["layer"]})

    rows = []
    jsonl = OUT / "pair_results.jsonl"
    with jsonl.open("w") as fout:
        for variant, data in [("original", data0), ("swap", data_swap)]:
            texts = option_texts(data)
            answer = str(data["answer"]).strip().upper()
            prompt, _ = process_prompt_generic(data, ds_cfg, prompt_suffix)
            print(f"\n=== {variant} GT={answer} ({texts.get(answer)}) ===", flush=True)

            for sev, aug_name in PROBE:
                if aug_name == "none":
                    corrupted = clean
                else:
                    params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                    augmenter = make_augmenter(aug_name, params, 42)
                    corrupted = augmenter([clean], 0)[0]

                hs_n = prefill_hs(model, processor, corrupted, prompt, layers_needed)
                corrupted_plus = add_image_gaussian_noise(
                    corrupted,
                    SIGMA,
                    stable_seed(0, "extraσ", INDEX, aug_name, sev, int(SIGMA)),
                )
                hs_np = prefill_hs(model, processor, corrupted_plus, prompt, layers_needed)
                vecs = {L: (hs_n[L] - hs_np[L]).contiguous() for L in layers_needed}
                del hs_n, hs_np

                for cfg in STEERS:
                    if cfg["name"] == "baseline":
                        text = free_decode(model, processor, corrupted, prompt, 16)
                    else:
                        L = int(cfg["layer"])
                        hk = MeanAddHook(vecs[L], cfg["gamma"])
                        try:
                            hk.attach(layer_modules[L - 1])
                            text = free_decode(model, processor, corrupted, prompt, 16)
                        finally:
                            hk.detach()
                    pred = extract_answer_letter(text)
                    pred_text = texts.get(pred, "") if pred else ""
                    rec = {
                        "variant": variant,
                        "aug": aug_name,
                        "severity": sev,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "answer": answer,
                        "pred": pred,
                        "pred_text": pred_text,
                        "correct": bool(pred) and pred == answer,
                        "concept_correct": bool(pred_text) and pred_text == GT_TEXT,
                        "response": text,
                        "options": texts,
                    }
                    rows.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                del vecs
                torch.cuda.empty_cache()

    # summarize
    summary = {"n": len(PROBE), "steers": STEERS, "by_variant": {}}
    for variant in ("original", "swap"):
        summary["by_variant"][variant] = {}
        for cfg in STEERS:
            name = cfg["name"]
            rs = [r for r in rows if r["variant"] == variant and r["config"] == name]
            n = len(rs)
            letter = sum(r["correct"] for r in rs) / n
            concept = sum(r["concept_correct"] for r in rs) / n
            from collections import Counter

            letters = Counter(r["pred"] or "∅" for r in rs)
            concepts = Counter(r["pred_text"] or "∅" for r in rs)
            # clean only
            clean_rs = [r for r in rs if r["aug"] == "none"]
            summary["by_variant"][variant][name] = {
                "n": n,
                "letter_acc": round(letter, 4),
                "concept_acc": round(concept, 4),
                "pred_letter": dict(letters),
                "pred_concept": dict(concepts),
                "clean": {
                    "pred": clean_rs[0]["pred"] if clean_rs else None,
                    "pred_text": clean_rs[0]["pred_text"] if clean_rs else None,
                    "letter_ok": clean_rs[0]["correct"] if clean_rs else None,
                    "concept_ok": clean_rs[0]["concept_correct"] if clean_rs else None,
                    "response": clean_rs[0]["response"] if clean_rs else None,
                },
            }
            print(
                f"{variant:8s} {name:20s} letter={letter:.1%} concept={concept:.1%} "
                f"letters={dict(letters)} clean={clean_rs[0]['pred']}/{clean_rs[0]['pred_text'][:20] if clean_rs else ''}",
                flush=True,
            )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
