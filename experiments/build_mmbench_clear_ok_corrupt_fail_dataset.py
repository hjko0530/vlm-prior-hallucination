#!/usr/bin/env python3
"""Build curated MMBench set: clear baseline OK, corrupted baseline FAIL.

Source: sticky option-swap probe clear_vs_corrupt paired rows.
Writes a self-contained folder with clear/corrupt images + samples.jsonl.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_vlm_robustbench_reason50_option_swap import (  # noqa: E402
    ITEMS,
    option_texts,
    permute_abcd,
    swap_perm,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import resize_max  # noqa: E402
import aug as vr_aug  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

SRC_PAIRED = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_steer_swap"
    / "clear_vs_corrupt"
    / "paired_rows.json"
)
SRC_CLEAR = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_steer_swap"
    / "clear_vs_corrupt"
    / "clear_baseline.jsonl"
)
# also pull corrupt preds / raw from main pair_results
SRC_PAIRS = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_steer_swap"
    / "pair_results.jsonl"
)

OUT = HERE / "datasets" / "mmbench_clear_ok_corrupt_fail"
AUG_SEED = 42
MAX_SIDE = 768


def main():
    paired = json.loads(SRC_PAIRED.read_text())
    cases = [r for r in paired if r["bucket"] == "clear_ok_corrupt_fail"]
    if not cases:
        raise SystemExit("no clear_ok_corrupt_fail rows found")

    clear_by = {}
    with SRC_CLEAR.open() as f:
        for line in f:
            r = json.loads(line)
            clear_by[(r["index"], r["variant"])] = r

    corrupt_by = {}
    with SRC_PAIRS.open() as f:
        for line in f:
            r = json.loads(line)
            if r["config"] != "baseline":
                continue
            corrupt_by[(r["index"], r["variant"], int(r["severity"]), r["aug"])] = r

    item_meta = {s["index"]: s for s in ITEMS}
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    by_index = {int(r["index"]): r for r in ds}

    out_clear = OUT / "images" / "clear"
    out_corrupt = OUT / "images" / "corrupt"
    out_clear.mkdir(parents=True, exist_ok=True)
    out_corrupt.mkdir(parents=True, exist_ok=True)

    samples = []
    for i, case in enumerate(sorted(cases, key=lambda x: (x["index"], x["variant"], x["aug"], x["severity"]))):
        idx = int(case["index"])
        variant = case["variant"]
        aug_name = case["aug"]
        sev = int(case["severity"])
        data0 = by_index[idx]
        meta = item_meta[idx]
        a, b = meta["swap"]
        perm = swap_perm(a, b)
        data_v = data0 if variant == "original" else permute_abcd(data0, perm)
        texts = option_texts(data_v)
        answer = str(data_v["answer"]).strip().upper()
        gt_text = option_texts(data0)[str(data0["answer"]).strip().upper()]
        prompt, _ = process_prompt_generic(data_v, ds_cfg, prompt_suffix)

        clean = data0["image"]
        if not isinstance(clean, Image.Image):
            clean = Image.open(clean).convert("RGB")
        else:
            clean = clean.convert("RGB")
        clean = resize_max(clean, MAX_SIDE)

        clear_name = f"{idx}.png"
        clear_path = out_clear / clear_name
        if not clear_path.exists():
            clean.save(clear_path)

        if aug_name == "none":
            corrupted = clean
            aug_params = {}
        else:
            aug_params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
            augmenter = make_augmenter(aug_name, aug_params, AUG_SEED)
            corrupted = augmenter([clean], 0)[0]

        corrupt_name = f"{idx}__{variant}__{aug_name}_s{sev}.png"
        corrupt_path = out_corrupt / corrupt_name
        corrupted.save(corrupt_path)

        c_clear = clear_by[(idx, variant)]
        c_corr = corrupt_by[(idx, variant, sev, aug_name)]

        sid = f"{idx}_{variant}_{aug_name}_s{sev}"
        samples.append(
            {
                "sample_id": sid,
                "selection": "clear_ok_corrupt_fail",
                "mmbench_index": idx,
                "category": data0["category"],
                "L2-category": data0["L2-category"],
                "role": meta["role"],
                "variant": variant,
                "swap": list(meta["swap"]),
                "aug": aug_name,
                "severity": sev,
                "aug_params": aug_params,
                "aug_seed": AUG_SEED,
                "max_side": MAX_SIDE,
                "question": data_v.get("question"),
                "hint": data_v.get("hint"),
                "options": {L: texts.get(L) for L in "ABCD" if L in texts},
                "answer_letter": answer,
                "gt_text": gt_text,
                "prompt": prompt,
                "clear_image": str(clear_path.relative_to(OUT)),
                "corrupt_image": str(corrupt_path.relative_to(OUT)),
                "clear_pred_letter": c_clear["pred"],
                "clear_pred_text": c_clear["pred_text"],
                "clear_raw": c_clear.get("raw"),
                "corrupt_pred_letter": c_corr["pred"],
                "corrupt_pred_text": c_corr.get("pred_text"),
                "corrupt_raw": c_corr.get("raw"),
                "source": {
                    "paired_rows": str(SRC_PAIRED),
                    "pair_results": str(SRC_PAIRS),
                    "model": "Qwen2.5-VL-7B-Instruct",
                    "protocol": "sticky MCQ option-swap probe; baseline free_decode",
                },
            }
        )
        if (i + 1) % 10 == 0:
            print(f"  wrote {i+1}/{len(cases)}", flush=True)

    samples_path = OUT / "samples.jsonl"
    with samples_path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    by_idx = Counter(s["mmbench_index"] for s in samples)
    by_aug = Counter(s["aug"] for s in samples)
    by_var = Counter(s["variant"] for s in samples)
    manifest = {
        "name": "mmbench_clear_ok_corrupt_fail",
        "description": (
            "Curated MMBench sticky-item cases where clear-image baseline is "
            "concept-correct but the same prompt on a corrupted image fails. "
            "Intended for studying corruption-caused errors (not prior/letter errors)."
        ),
        "n_samples": len(samples),
        "n_unique_images": len(by_idx),
        "criteria": {
            "clear_concept_correct": True,
            "corrupt_concept_correct": False,
            "scoring": "free_decode letter → option text vs GT concept",
            "exclude_aug_none": True,
        },
        "counts": {
            "by_mmbench_index": dict(sorted(by_idx.items())),
            "by_variant": dict(by_var),
            "by_aug": dict(by_aug.most_common()),
        },
        "reproduction": {
            "aug_seed": AUG_SEED,
            "max_side": MAX_SIDE,
            "prompt": "mmbench direct/standard",
        },
        "files": {
            "samples": "samples.jsonl",
            "clear_images": "images/clear/",
            "corrupt_images": "images/corrupt/",
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # tiny loader stub
    (OUT / "load_samples.py").write_text(
        '''#!/usr/bin/env python3
"""Load curated clear_ok→corrupt_fail samples."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def load_samples():
    rows = []
    with (ROOT / "samples.jsonl").open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def resolve(sample, key: str) -> Path:
    return ROOT / sample[key]

if __name__ == "__main__":
    xs = load_samples()
    print(f"n={len(xs)}")
    print(xs[0]["sample_id"], xs[0]["aug"], xs[0]["corrupt_pred_text"])
'''
    )

    print(json.dumps(manifest, indent=2), flush=True)
    print(f"DONE {OUT} n={len(samples)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )
    main()
