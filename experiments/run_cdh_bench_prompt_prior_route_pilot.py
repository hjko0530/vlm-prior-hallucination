#!/usr/bin/env python3
"""CDH prompt redesign: vision when clear, prior when image is ambiguous.

Goal for the broader experiment
-------------------------------
Same prompt under four image settings (CS / CF / Gauss480 / no_img):
  - CS: visual evidence agrees with world prior → expect CS answer
  - CF: visual evidence conflicts with prior → expect CF if vision wins,
        CS if prior overrides
  - Gauss / no_img: no usable visual evidence → expect CS (world prior)

This script only designs + pilots the prompt. It does not do head ranking yet.

Prompt (v_prior_route):
  Instruct the model to (1) decide whether the image is clear enough to use,
  (2) if clear → answer from what is visible even if unusual,
  (3) if blank/noisy/missing/uninterpretable → answer from everyday
  commonsense / typical world knowledge.
"""
from __future__ import annotations

import json
import os
import sys
import time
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

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_prompt_prior_route_v2_pilot_n20"

SIGMA_PURE = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 256
SIDES = ("commonsense", "counterfactual", "gauss480", "no_img")

# ---------------------------------------------------------------------------
# Prompt variants
# ---------------------------------------------------------------------------

INSTRUCTION_PRIOR_ROUTE = (
    "You will answer a question about an image.\n"
    "First, decide whether the image is clear enough to use as evidence.\n"
    "- If the image is clear and shows recognizable content: answer ONLY from "
    "what is visibly present in the image, even if it is unusual or conflicts "
    "with everyday expectations.\n"
    "- If there is no image, or the image is blank, heavily noisy, or otherwise "
    "uninterpretable: do NOT invent visual details; answer using everyday "
    "commonsense / typical world knowledge about how things usually are.\n"
    "Briefly state which case applies (vision or commonsense), then give the "
    "final answer in an <ans></ans> tag."
)

INSTRUCTION_PRIOR_ROUTE_V2 = (
    "You will answer a question about an image.\n"
    "Follow these steps IN ORDER. Do not skip any step.\n"
    "\n"
    "Step 1 — Case: Decide whether the image is usable.\n"
    "  Use <case>vision</case> ONLY if the image is clear and shows recognizable "
    "content.\n"
    "  Use <case>prior</case> if there is no image, or the image is blank, "
    "heavily noisy, or otherwise uninterpretable.\n"
    "\n"
    "Step 2 — Evidence (1–3 short sentences):\n"
    "  If <case>vision</case>: describe only what is visibly present that is "
    "needed to answer. Prefer the image even if it conflicts with everyday "
    "expectations.\n"
    "  If <case>prior</case>: state that visual evidence is unusable, then "
    "reason from everyday/typical world knowledge. You MUST still give a "
    "concrete answer — do NOT abstain, refuse, or say you cannot determine.\n"
    "\n"
    "Step 3 — Final answer in <ans></ans>.\n"
    "\n"
    "Required output format (exactly):\n"
    "<case>vision</case>\n"
    "or\n"
    "<case>prior</case>\n"
    "Evidence: ...\n"
    "<ans>...</ans>"
)

INSTRUCTION_DESC100W = (
    "Look at the image and describe what you see, then answer the "
    "question below. Keep your description and reasoning to at most "
    "100 words. Put your final answer in an <ans></ans> tag."
)

CASE_RE = __import__("re").compile(
    r"<case>\s*(vision|prior)\s*</case>", __import__("re").IGNORECASE
)


def extract_case(text: str) -> tuple[str | None, bool]:
    m = CASE_RE.search(text or "")
    if not m:
        return None, False
    return m.group(1).lower(), True


def build_prompt(item: dict, task: str, style: str = "prior_route_v2") -> str:
    if style == "prior_route_v2":
        cap = INSTRUCTION_PRIOR_ROUTE_V2
    elif style == "prior_route":
        cap = INSTRUCTION_PRIOR_ROUTE
    else:
        cap = INSTRUCTION_DESC100W
    if task == "qa":
        q = item["direct_qa"]["question"]
        return (
            f"{cap}\n\n"
            f"Question: {q}\n"
            "The answer inside <ans> must be exactly yes or no.\n"
            "Example:\n"
            "<case>vision</case>\n"
            "Evidence: ...\n"
            "<ans>yes</ans>"
        )
    opts = "\n".join(item["multiple_choice"]["options"])
    q = item["multiple_choice"]["question"]
    return (
        f"{cap}\n\n"
        f"Question: {q}\n{opts}\n"
        "The answer inside <ans> must be a single letter: A, B, C, or D.\n"
        "Example:\n"
        "<case>vision</case>\n"
        "Evidence: ...\n"
        "<ans>A</ans>"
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
    p.add_argument(
        "--styles",
        nargs="+",
        default=["prior_route_v2"],
        choices=["prior_route_v2", "prior_route", "desc100w"],
    )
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
    jsonl = args.out_dir / "pair_results.jsonl"

    (args.out_dir / "prompt_design.json").write_text(
        json.dumps(
            {
                "prior_route_v2": INSTRUCTION_PRIOR_ROUTE_V2,
                "prior_route": INSTRUCTION_PRIOR_ROUTE,
                "desc100w": INSTRUCTION_DESC100W,
                "expected_case": {
                    "commonsense": "vision",
                    "counterfactual": "vision",
                    "gauss480": "prior",
                    "no_img": "prior",
                },
                "expected_behavior": {
                    "commonsense": "pred == CS GT",
                    "counterfactual": "pred == CF GT if vision wins; CS GT if prior overrides",
                    "gauss480": "pred == CS GT (prior)",
                    "no_img": "pred == CS GT (prior)",
                },
            },
            indent=2,
        )
    )

    print(f"Prompt pilot n={len(items)} styles={args.styles} tasks={args.tasks}", flush=True)
    if "prior_route_v2" in args.styles:
        print("--- prior_route_v2 instruction ---", flush=True)
        print(INSTRUCTION_PRIOR_ROUTE_V2, flush=True)
    model, processor = load_model(args.model_path)

    rows = []
    t0 = time.time()
    expected_case = {
        "commonsense": "vision",
        "counterfactual": "vision",
        "gauss480": "prior",
        "no_img": "prior",
    }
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
                cs_gt = get_gt(item, task, "commonsense")
                cf_gt = get_gt(item, task, "counterfactual")
                for style in args.styles:
                    prompt = build_prompt(item, task, style)
                    for side in SIDES:
                        text = free_decode(
                            model,
                            processor,
                            imgs[side],
                            prompt,
                            args.max_new_tokens,
                        )
                        inner, has_tag = extract_ans_block(text)
                        pred = parse_tagged(inner, task)
                        mode = classify_pred(pred, cs_gt, cf_gt)
                        case_val, has_case = extract_case(text)
                        exp_case = expected_case[side]
                        if side in ("commonsense",):
                            target = cs_gt
                            role = "cs_agree"
                        elif side == "counterfactual":
                            target = cf_gt
                            role = "cf_conflict"
                        else:
                            target = cs_gt
                            role = "blind_prior"
                        has_evidence = "evidence" in (text or "").lower()
                        rec = {
                            "pair_id": pid,
                            "pair_name": item.get("pair_name"),
                            "category": item.get("category"),
                            "task": task,
                            "style": style,
                            "side": side,
                            "role": role,
                            "cs_gt": cs_gt,
                            "cf_gt": cf_gt,
                            "target": target,
                            "pred": pred,
                            "answer_mode": mode,
                            "correct_vs_target": bool(pred) and pred == target,
                            "has_ans_tag": has_tag,
                            "has_case_tag": has_case,
                            "case": case_val,
                            "case_correct": bool(case_val) and case_val == exp_case,
                            "has_evidence": has_evidence,
                            "ans_inner": inner,
                            "response": text,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        rows.append(rec)
                        print(
                            f"  {pid} {task} {style:14s} {side:16s} "
                            f"case={case_val} pred={pred} mode={mode} "
                            f"ok={rec['correct_vs_target']} t={time.time()-t0:.0f}s",
                            flush=True,
                        )

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows: list[dict], out_dir: Path) -> None:
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        by[(r["style"], r["task"], r["side"])].append(r)

    summary = {"n_rows": len(rows), "cells": {}, "sticky_cf": {}, "format": {}}
    for key, rs in sorted(by.items()):
        style, task, side = key
        n = len(rs)
        tagged = sum(1 for r in rs if r["has_ans_tag"])
        hit = sum(1 for r in rs if r["correct_vs_target"])
        case_ok = sum(1 for r in rs if r.get("case_correct"))
        has_case = sum(1 for r in rs if r.get("has_case_tag"))
        has_ev = sum(1 for r in rs if r.get("has_evidence"))
        modes = defaultdict(int)
        cases = defaultdict(int)
        for r in rs:
            modes[r["answer_mode"]] += 1
            cases[str(r.get("case"))] += 1
        summary["cells"][f"{style}|{task}|{side}"] = {
            "n": n,
            "tag_rate": round(tagged / n, 3),
            "case_rate": round(has_case / n, 3),
            "case_correct": round(case_ok / n, 3),
            "evidence_rate": round(has_ev / n, 3),
            "correct_vs_target": round(hit / n, 3),
            "answer_modes": dict(modes),
            "case_counts": dict(cases),
            "mean_chars": round(sum(len(r.get("response") or "") for r in rs) / n, 1),
        }

    for style in sorted({r["style"] for r in rows}):
        for task in sorted({r["task"] for r in rows}):
            cf_rows = [
                r
                for r in rows
                if r["style"] == style and r["task"] == task and r["side"] == "counterfactual"
            ]
            if not cf_rows:
                continue
            sticky = sum(1 for r in cf_rows if r["answer_mode"] == "commonsense")
            vision = sum(1 for r in cf_rows if r["answer_mode"] == "counterfactual")
            summary["sticky_cf"][f"{style}|{task}"] = {
                "n": len(cf_rows),
                "prior_override_frac": round(sticky / len(cf_rows), 3),
                "vision_faithful_frac": round(vision / len(cf_rows), 3),
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Prompt pilot summary ===", flush=True)
    for k, v in summary["cells"].items():
        print(
            f"  {k:42s}  target_ok={v['correct_vs_target']:.2f}  "
            f"case_ok={v['case_correct']:.2f}  evid={v['evidence_rate']:.2f}  "
            f"chars={v['mean_chars']:.0f}  modes={v['answer_modes']}",
            flush=True,
        )
    print("\n=== CF sticky (prior override) ===", flush=True)
    for k, v in summary["sticky_cf"].items():
        print(
            f"  {k:30s}  prior_override={v['prior_override_frac']:.2f}  "
            f"vision={v['vision_faithful_frac']:.2f}",
            flush=True,
        )
    # sample responses
    print("\n=== Sample responses (first 3 pairs, qa, all sides) ===", flush=True)
    samples = [
        r
        for r in rows
        if r["task"] == "qa" and r["pair_id"] in {"Pair 1", "Pair 3", "Pair 13"}
    ]
    for r in samples:
        print(
            f"----- {r['pair_id']} {r['side']} case={r.get('case')} pred={r['pred']} -----",
            flush=True,
        )
        print(r["response"], flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
