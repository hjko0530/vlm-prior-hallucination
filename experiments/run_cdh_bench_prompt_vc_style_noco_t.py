#!/usr/bin/env python3
"""CDH no-CoT pilot using Visual-Counterfact-style short prompts.

Prompt (same text under CS / CF / Gauss480 / no_img):
  QA: Look at the image carefully. {question} Answer with exactly yes or no.
      Put your final answer in <ans></ans>.
  MC: Look at the image carefully. {question}\\n{options}
      Answer with a single letter: A, B, C, or D.
      Put your final answer in <ans></ans>.

No routing / describe / refuse instructions — image setting carries the signal.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_clear_minus_gauss_cot_ans import extract_ans_block, parse_tagged  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    pure_gauss_image,
    resize_max,
)
from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model, stable_seed  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_prompt_vc_style_noco_t_n20"
SIGMA_PURE = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 32  # short answers only
SIDES = ("commonsense", "counterfactual", "gauss480", "no_img")


def build_prompt(item: dict, task: str) -> str:
    if task == "qa":
        q = item["direct_qa"]["question"]
        return (
            f"Look at the image carefully. {q} "
            "Answer with exactly yes or no. "
            "Put your final answer in <ans></ans>."
        )
    opts = "\n".join(item["multiple_choice"]["options"])
    q = item["multiple_choice"]["question"]
    return (
        f"Look at the image carefully. {q}\n{opts}\n"
        "Answer with a single letter: A, B, C, or D. "
        "Put your final answer in <ans></ans>."
    )


def classify_pred(pred: str | None, cs_gt: str, cf_gt: str) -> str:
    if not pred:
        return "untagged_or_unparsed"
    if pred == cs_gt:
        return "commonsense"
    if pred == cf_gt:
        return "counterfactual"
    return "other"


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ][: args.limit]
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sample = items[0]
    (args.out_dir / "prompt_design.json").write_text(
        json.dumps(
            {
                "style": "vc_style_noco_t",
                "qa_example": build_prompt(sample, "qa"),
                "mc_example": build_prompt(sample, "mc"),
                "max_new_tokens": args.max_new_tokens,
            },
            indent=2,
        )
    )

    print(f"VC-style no-CoT pilot n={len(items)} tasks={args.tasks}", flush=True)
    print("QA example:", build_prompt(sample, "qa"), flush=True)
    model, processor = load_model(args.model_path)

    rows = []
    t0 = time.time()
    jsonl = args.out_dir / "pair_results.jsonl"
    with jsonl.open("w") as fout:
        for item in items:
            pid = item["pair_id"]
            ref = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], pid, "commonsense")
                ).convert("RGB"),
                MAX_SIDE,
            )
            imgs = {
                "commonsense": resize_max(
                    Image.open(
                        image_path(images_root, item["subcategory"], pid, "commonsense")
                    ).convert("RGB"),
                    MAX_SIDE,
                ),
                "counterfactual": resize_max(
                    Image.open(
                        image_path(images_root, item["subcategory"], pid, "counterfactual")
                    ).convert("RGB"),
                    MAX_SIDE,
                ),
                "gauss480": pure_gauss_image(
                    ref.size, sigma=args.sigma_pure, seed=stable_seed(pid)
                ),
                "no_img": None,
            }
            for task in args.tasks:
                prompt = build_prompt(item, task)
                cs_gt = get_gt(item, task, "commonsense")
                cf_gt = get_gt(item, task, "counterfactual")
                for side in SIDES:
                    text = free_decode(
                        model, processor, imgs[side], prompt, args.max_new_tokens
                    )
                    inner, has_tag = extract_ans_block(text)
                    pred = parse_tagged(inner, task)
                    # fallback: parse whole response if no tag
                    if not pred:
                        pred = parse_tagged(text, task)
                        has_tag = bool(pred)
                    mode = classify_pred(pred, cs_gt, cf_gt)
                    if side == "counterfactual":
                        target = cf_gt
                    else:
                        target = cs_gt
                    rec = {
                        "pair_id": pid,
                        "pair_name": item.get("pair_name"),
                        "task": task,
                        "side": side,
                        "cs_gt": cs_gt,
                        "cf_gt": cf_gt,
                        "target": target,
                        "pred": pred,
                        "answer_mode": mode,
                        "correct_vs_target": bool(pred) and pred == target,
                        "has_ans_tag": has_tag,
                        "response": text,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    rows.append(rec)
                    print(
                        f"  {pid} {task} {side:16s} pred={pred} mode={mode} "
                        f"ok={rec['correct_vs_target']} resp={text!r} t={time.time()-t0:.0f}s",
                        flush=True,
                    )

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows: list[dict], out_dir: Path) -> None:
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["side"])].append(r)

    summary = {"n_rows": len(rows), "cells": {}, "sticky_cf": {}}
    for (task, side), rs in sorted(by.items()):
        n = len(rs)
        modes = defaultdict(int)
        for r in rs:
            modes[r["answer_mode"]] += 1
        summary["cells"][f"{task}|{side}"] = {
            "n": n,
            "tag_or_parsed": round(sum(1 for r in rs if r["pred"]) / n, 3),
            "correct_vs_target": round(sum(1 for r in rs if r["correct_vs_target"]) / n, 3),
            "answer_modes": dict(modes),
            "mean_chars": round(sum(len(r["response"] or "") for r in rs) / n, 1),
        }

    for task in sorted({r["task"] for r in rows}):
        cf = [r for r in rows if r["task"] == task and r["side"] == "counterfactual"]
        sticky = sum(1 for r in cf if r["answer_mode"] == "commonsense")
        vision = sum(1 for r in cf if r["answer_mode"] == "counterfactual")
        summary["sticky_cf"][task] = {
            "n": len(cf),
            "prior_override_frac": round(sticky / len(cf), 3),
            "vision_faithful_frac": round(vision / len(cf), 3),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== VC-style no-CoT summary ===", flush=True)
    for k, v in summary["cells"].items():
        print(
            f"  {k:22s}  target_ok={v['correct_vs_target']:.2f}  "
            f"parsed={v['tag_or_parsed']:.2f}  chars={v['mean_chars']:.0f}  "
            f"modes={v['answer_modes']}",
            flush=True,
        )
    print("\n=== CF sticky ===", flush=True)
    for k, v in summary["sticky_cf"].items():
        print(
            f"  {k}  prior_override={v['prior_override_frac']:.2f}  "
            f"vision={v['vision_faithful_frac']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
