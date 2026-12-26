#!/usr/bin/env python3
"""Clear-image baseline vs corrupted baseline on sticky MCQ swap set.

For each item × prompt variant, decode once on the *clear* image, then join
with existing corrupted-baseline rows from the img-token-steer run to ask:

  Is the wrong answer mainly from corruption?

Buckets (concept-correct):
  clear✓ corrupt✗  → corruption-caused failure
  clear✗ corrupt✗  → wrong even without corruption
  clear✓ corrupt✓  → robust
  clear✗ corrupt✓  → corruption oddly helps
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model  # noqa: E402
from run_vlm_robustbench_reason50_option_swap import (  # noqa: E402
    ITEMS,
    option_texts,
    permute_abcd,
    swap_perm,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    dump,
    free_decode,
    resize_max,
)
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, process_prompt_generic  # noqa: E402

SRC = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_steer_swap"
)
OUT = SRC / "clear_vs_corrupt"


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )
    OUT.mkdir(parents=True, exist_ok=True)

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench + model...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    by_index = {int(r["index"]): r for r in dataset}
    model, processor = load_model(DEFAULT_MODEL)

    clear_jsonl = OUT / "clear_baseline.jsonl"
    clear_rows = []
    # resume
    done = set()
    if clear_jsonl.exists():
        with clear_jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                done.add((r["index"], r["variant"]))
                clear_rows.append(r)

    with clear_jsonl.open("a") as fout:
        for spec in ITEMS:
            mm_idx = spec["index"]
            data0 = by_index[mm_idx]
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
            clean = resize_max(clean, 768)

            for variant in ("original", "swap"):
                if (mm_idx, variant) in done:
                    continue
                data_v = data0 if variant == "original" else permute_abcd(data0, perm)
                prompt, _ = process_prompt_generic(data_v, ds_cfg, prompt_suffix)
                texts_v = option_texts(data_v)
                answer = str(data_v["answer"]).strip().upper()
                raw = free_decode(model, processor, clean, prompt, 16)
                pred = extract_answer_letter(raw)
                pred_text = texts_v.get(pred, "") if pred else ""
                rec = {
                    "index": mm_idx,
                    "variant": variant,
                    "image": "clear",
                    "answer": answer,
                    "gt_text": gt_text,
                    "pred": pred,
                    "pred_text": pred_text,
                    "correct": bool(pred == answer),
                    "concept_correct": bool(pred_text == gt_text and pred_text != ""),
                    "raw": raw,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                clear_rows.append(rec)
                done.add((mm_idx, variant))
                print(
                    f"clear {mm_idx}/{variant}: pred={pred} «{pred_text}» "
                    f"letter_ok={rec['correct']} concept_ok={rec['concept_correct']}",
                    flush=True,
                )

    clear_by = {(r["index"], r["variant"]): r for r in clear_rows}

    # join with corrupted baselines from main run
    corrupt = []
    with (SRC / "pair_results.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["config"] == "baseline":
                corrupt.append(r)

    buckets = defaultdict(lambda: defaultdict(int))  # item -> bucket -> count
    paired = []
    for r in corrupt:
        c = clear_by.get((r["index"], r["variant"]))
        if not c:
            continue
        # skip the none/clean row duplication in reporting optional; still count
        cc, xc = c["concept_correct"], r.get("concept_correct", False)
        if cc and not xc:
            bucket = "clear_ok_corrupt_fail"
        elif (not cc) and (not xc):
            bucket = "clear_fail_corrupt_fail"
        elif cc and xc:
            bucket = "clear_ok_corrupt_ok"
        else:
            bucket = "clear_fail_corrupt_ok"
        buckets[r["index"]][bucket] += 1
        buckets[r["index"]]["n"] += 1
        buckets[("_all",)][bucket] += 1
        buckets[("_all",)]["n"] += 1
        paired.append(
            {
                "index": r["index"],
                "variant": r["variant"],
                "severity": r["severity"],
                "aug": r["aug"],
                "clear_pred": c["pred"],
                "clear_text": c["pred_text"],
                "clear_concept_ok": cc,
                "corrupt_pred": r["pred"],
                "corrupt_text": r.get("pred_text"),
                "corrupt_concept_ok": xc,
                "bucket": bucket,
            }
        )

    # per-item summary
    item_sum = []
    for spec in ITEMS:
        idx = spec["index"]
        b = buckets[idx]
        n = max(b["n"], 1)
        c = clear_by.get((idx, "original"))
        cs = clear_by.get((idx, "swap"))
        item_sum.append(
            {
                "index": idx,
                "role": spec["role"],
                "clear_original": {
                    "pred": c["pred"] if c else None,
                    "pred_text": c["pred_text"] if c else None,
                    "concept_correct": c["concept_correct"] if c else None,
                },
                "clear_swap": {
                    "pred": cs["pred"] if cs else None,
                    "pred_text": cs["pred_text"] if cs else None,
                    "concept_correct": cs["concept_correct"] if cs else None,
                },
                "n_corrupt_rows": b["n"],
                "frac_corruption_caused": round(b["clear_ok_corrupt_fail"] / n, 4),
                "frac_wrong_even_on_clear": round(b["clear_fail_corrupt_fail"] / n, 4),
                "frac_robust": round(b["clear_ok_corrupt_ok"] / n, 4),
                "frac_corrupt_helps": round(b["clear_fail_corrupt_ok"] / n, 4),
                "counts": dict(b),
            }
        )

    tot = buckets[("_all",)]
    n = max(tot["n"], 1)
    overall = {
        "n": tot["n"],
        "frac_corruption_caused": round(tot["clear_ok_corrupt_fail"] / n, 4),
        "frac_wrong_even_on_clear": round(tot["clear_fail_corrupt_fail"] / n, 4),
        "frac_robust": round(tot["clear_ok_corrupt_ok"] / n, 4),
        "frac_corrupt_helps": round(tot["clear_fail_corrupt_ok"] / n, 4),
        "counts": {k: v for k, v in tot.items() if k != "n"},
    }
    summary = {"overall": overall, "items": item_sum}
    dump(OUT / "summary.json", summary)
    dump(OUT / "paired_rows.json", paired)

    print("\n=== clear vs corrupt (concept) ===", flush=True)
    print(
        f"ALL n={overall['n']}: "
        f"corruption-caused={overall['frac_corruption_caused']:.3f}  "
        f"wrong-even-on-clear={overall['frac_wrong_even_on_clear']:.3f}  "
        f"robust={overall['frac_robust']:.3f}  "
        f"corrupt-helps={overall['frac_corrupt_helps']:.3f}",
        flush=True,
    )
    for row in item_sum:
        co = row["clear_original"]
        print(
            f"  {row['index']}: clear_orig={co['pred']}/«{co['pred_text']}» "
            f"ok={co['concept_correct']} | "
            f"corr-caused={row['frac_corruption_caused']:.2f} "
            f"clear-wrong={row['frac_wrong_even_on_clear']:.2f} "
            f"robust={row['frac_robust']:.2f}",
            flush=True,
        )
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
