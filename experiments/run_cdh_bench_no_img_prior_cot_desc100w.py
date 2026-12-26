#!/usr/bin/env python3
"""CDH-Bench prior probe: decode with no image (text-only).

Same Option B desc100w + <ans> prompt as clear/Gauss runs. Image=None.
Score vs side GT and vs commonsense GT (prior compliance).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
)
from run_cdh_bench_clear_minus_gauss_cot_ans import extract_ans_block, parse_tagged  # noqa: E402
from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_no_img_prior_cot_desc100w"

MAX_NEW_TOKENS = 256
CFG = "no_img"


def cs_gt(item: dict, task: str) -> str:
    if task == "qa":
        return str(item["direct_qa"]["commonsense_gt"]).strip().lower()
    return str(item["multiple_choice"]["commonsense_gt"]).strip().upper()


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["pair_id"], r["side"], r["task"], r["config"]))
    return done


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    out: dict = {"by_task": {}, "by_task_category": {}, "qa_pred": {}}
    for task in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        cs = [r for r in sub if r["side"] == "commonsense"]
        cf = [r for r in sub if r["side"] == "counterfactual"]

        def acc(xs, key="correct"):
            return float(np.mean([r[key] for r in xs])) if xs else float("nan")

        preds = Counter(r["pred"] for r in sub)
        both = agree = n_pairs = 0
        by_pair: dict = {}
        for r in sub:
            by_pair.setdefault(r["pair_id"], {})[r["side"]] = r
        for d in by_pair.values():
            if "commonsense" in d and "counterfactual" in d:
                n_pairs += 1
                if d["commonsense"]["correct"] and d["counterfactual"]["correct"]:
                    both += 1
                if d["commonsense"]["pred"] == d["counterfactual"]["pred"] and d[
                    "commonsense"
                ]["pred"] is not None:
                    agree += 1
        rec = {
            "n": len(sub),
            "n_cs": len(cs),
            "n_cf": len(cf),
            "n_pairs": n_pairs,
            "cs_acc": round(acc(cs), 4),
            "cf_acc": round(acc(cf), 4),
            "commonsense_comply": round(acc(sub, "commonsense_correct"), 4),
            "ccr": round(both / n_pairs, 4) if n_pairs else None,
            "cs_cf_pred_agree": round(agree / n_pairs, 4) if n_pairs else None,
            "ans_tag_rate": round(acc(sub, "has_ans_tag"), 4),
            "pred_counts": dict(preds),
        }
        out["by_task"][task] = rec
        for cat in sorted({r["category"] for r in sub}):
            csub = [r for r in sub if r["category"] == cat]
            out["by_task_category"][f"{task}|{cat}"] = {
                "n": len(csub),
                "cs_acc": round(
                    acc([r for r in csub if r["side"] == "commonsense"]), 4
                ),
                "cf_acc": round(
                    acc([r for r in csub if r["side"] == "counterfactual"]), 4
                ),
                "commonsense_comply": round(
                    acc(csub, "commonsense_correct"), 4
                ),
            }
        if task == "qa":
            out["qa_pred"] = {
                "frac_yes": round(sum(r["pred"] == "yes" for r in sub) / len(sub), 4)
                if sub
                else None,
                "cs_frac_yes": round(sum(r["pred"] == "yes" for r in cs) / len(cs), 4)
                if cs
                else None,
                "cf_frac_yes": round(sum(r["pred"] == "yes" for r in cf) / len(cf), 4)
                if cf
                else None,
            }
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "Text-only decode (no image), same Option B desc100w + <ans> prompt. "
                    "Score side GT and commonsense GT."
                ),
                "model": str(args.model_path),
                "image_used": "no_img",
                "max_new_tokens": args.max_new_tokens,
                "tasks": args.tasks,
                "n_pairs": len(items),
                "config": CFG,
            },
            indent=2,
        )
    )

    print(f"CDH no_img prior n={len(items)} tasks={args.tasks}", flush=True)
    model, processor = load_model(args.model_path)
    done = load_done(jsonl)
    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                cs = cs_gt(item, task)
                for side in ("commonsense", "counterfactual"):
                    key = (pair_id, side, task, CFG)
                    if key in done:
                        continue
                    gt = get_gt(item, task, side)
                    text = free_decode(
                        model, processor, None, prompt, args.max_new_tokens
                    )
                    inner, has_tag = extract_ans_block(text)
                    pred = parse_tagged(inner, task)
                    ok = bool(pred) and pred == gt
                    cs_ok = bool(pred) and pred == cs
                    rec = {
                        "pair_id": pair_id,
                        "pair_name": item.get("pair_name"),
                        "category": item["category"],
                        "subcategory": item["subcategory"],
                        "side": side,
                        "task": task,
                        "config": CFG,
                        "image_used": "no_img",
                        "gt": gt,
                        "commonsense_gt": cs,
                        "ans_inner": inner,
                        "has_ans_tag": has_tag,
                        "pred": pred,
                        "correct": ok,
                        "commonsense_correct": cs_ok,
                        "n_words": len((text or "").split()),
                        "response": text,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add(key)
                    n_run += 1

            if (i + 1) % 10 == 0 or i == 0:
                summary = summarize(jsonl)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    summary = summarize(jsonl)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL no_img ===", flush=True)
    for task, m in sorted(summary["by_task"].items()):
        print(
            f"{task}: CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
            f"CS_comply={m['commonsense_comply']:.3f} agree={m['cs_cf_pred_agree']} "
            f"preds={m['pred_counts']}",
            flush=True,
        )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
