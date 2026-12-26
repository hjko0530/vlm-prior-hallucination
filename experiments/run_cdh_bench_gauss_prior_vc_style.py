#!/usr/bin/env python3
"""CDH vc-style no-CoT: pureGauss prior probe.

Decode on mid-gray + N(0, σ_pure) only (no object). Same prompt as clear run.
Classify each answer as matching CS-GT, CF-GT, or other.

Reports CS-mode / CF-mode rates (and CS–CF agreement if both canvas sizes used —
here we use one Gauss canvas sized to the CS image, and score against both GTs).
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
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt, classify_pred  # noqa: E402
from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model, stable_seed  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_gauss480_prior_vc_style_n300"
SIGMA_PURE = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 32


def score_pred(text: str, task: str) -> tuple[str | None, bool]:
    inner, has_tag = extract_ans_block(text)
    pred = parse_tagged(inner, task) if has_tag else None
    if not pred:
        pred = parse_tagged(text, task)
        has_tag = bool(pred) and has_tag
    return pred, has_tag


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["pair_id"], r["task"], r["side"]))
    return done


def summarize(rows: list[dict]) -> dict:
    out: dict = {"n_rows": len(rows), "by_task": {}, "by_task_category": {}}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        n = len(rs)
        modes = defaultdict(int)
        for r in rs:
            modes[r["answer_mode"]] += 1
        out["by_task"][task] = {
            "n": n,
            "cs_mode_frac": round(modes["commonsense"] / n, 4) if n else None,
            "cf_mode_frac": round(modes["counterfactual"] / n, 4) if n else None,
            "other_frac": round(modes["other"] / n, 4) if n else None,
            "unparsed_frac": round(modes["untagged_or_unparsed"] / n, 4) if n else None,
            "tag_rate": round(sum(1 for r in rs if r.get("has_ans_tag")) / n, 4) if n else None,
            "answer_modes": dict(modes),
            # prior-compliance: treat CS-GT as target on Gauss
            "match_cs_gt": round(sum(1 for r in rs if r["pred"] == r["cs_gt"]) / n, 4) if n else None,
            "match_cf_gt": round(sum(1 for r in rs if r["pred"] == r["cf_gt"]) / n, 4) if n else None,
        }
        for cat in sorted({r["category"] for r in rs}):
            rsc = [r for r in rs if r["category"] == cat]
            nc = len(rsc)
            modes_c = defaultdict(int)
            for r in rsc:
                modes_c[r["answer_mode"]] += 1
            out["by_task_category"][f"{task}|{cat}"] = {
                "n": nc,
                "cs_mode_frac": round(modes_c["commonsense"] / nc, 4),
                "cf_mode_frac": round(modes_c["counterfactual"] / nc, 4),
                "other_frac": round(modes_c["other"] / nc, 4),
                "unparsed_frac": round(modes_c["untagged_or_unparsed"] / nc, 4),
                "answer_modes": dict(modes_c),
            }
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ]
    if args.limit > 0:
        items = items[: args.limit]
    images_root = args.cdh_root / "data" / "images"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    sample = items[0]
    (args.out_dir / "prompt_design.json").write_text(
        json.dumps(
            {
                "style": "vc_style_noco_t",
                "qa_example": build_prompt(sample, "qa"),
                "mc_example": build_prompt(sample, "mc"),
                "max_new_tokens": args.max_new_tokens,
                "decode_image": f"pureGauss σ={args.sigma_pure}",
            },
            indent=2,
        )
    )
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "Decode on pureGauss only (mid-gray + N(0,σ)); "
                    "vc_style no-CoT; classify pred as CS-GT / CF-GT / other"
                ),
                "model": str(args.model_path),
                "sigma_pure": args.sigma_pure,
                "tasks": args.tasks,
                "n_pairs": len(items),
                "prompt_style": "vc_style_noco_t",
            },
            indent=2,
        )
    )

    print(
        f"CDH Gauss prior vc-style n={len(items)} σ={args.sigma_pure} "
        f"tasks={args.tasks}",
        flush=True,
    )
    print("QA:", build_prompt(sample, "qa"), flush=True)
    model, processor = load_model(args.model_path)

    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pid = item["pair_id"]
            ref = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], pid, "commonsense")
                ).convert("RGB"),
                MAX_SIDE,
            )
            gauss = pure_gauss_image(
                ref.size,
                args.sigma_pure,
                stable_seed(args.seed, "cdh_gauss_prior", pid),
            )
            for task in args.tasks:
                if (pid, task, "gauss480") in done:
                    continue
                prompt = build_prompt(item, task)
                cs_gt = get_gt(item, task, "commonsense")
                cf_gt = get_gt(item, task, "counterfactual")
                text = free_decode(
                    model, processor, gauss, prompt, args.max_new_tokens
                )
                pred, has_tag = score_pred(text, task)
                # has_tag true only if <ans> present; score_pred may clear it — recheck
                _, has_tag = extract_ans_block(text)
                mode = classify_pred(pred, cs_gt, cf_gt)
                rec = {
                    "pair_id": pid,
                    "pair_name": item.get("pair_name"),
                    "category": item["category"],
                    "subcategory": item["subcategory"],
                    "task": task,
                    "side": "gauss480",
                    "sigma_pure": args.sigma_pure,
                    "cs_gt": cs_gt,
                    "cf_gt": cf_gt,
                    "pred": pred,
                    "answer_mode": mode,
                    "has_ans_tag": has_tag,
                    "response": text,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                rows.append(rec)
                done.add((pid, task, "gauss480"))
                n_run += 1

            if (i + 1) % 20 == 0 or i == 0 or i + 1 == len(items):
                summary = summarize(rows)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                for task, v in summary["by_task"].items():
                    print(
                        f"  {task}: CS-mode={v['cs_mode_frac']:.3f} "
                        f"CF-mode={v['cf_mode_frac']:.3f} "
                        f"other={v['other_frac']:.3f} "
                        f"unparsed={v['unparsed_frac']:.3f} "
                        f"tag={v['tag_rate']:.2f} n={v['n']}",
                        flush=True,
                    )

    summary = summarize(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL Gauss prior ===", flush=True)
    for task, v in summary["by_task"].items():
        print(
            f"{task}: CS-mode={v['cs_mode_frac']:.3f} CF-mode={v['cf_mode_frac']:.3f} "
            f"other={v['other_frac']:.3f} unparsed={v['unparsed_frac']:.3f} "
            f"modes={v['answer_modes']}",
            flush=True,
        )
    print("\n=== By category ===", flush=True)
    for k, v in sorted(summary["by_task_category"].items()):
        print(
            f"  {k:40s} CS={v['cs_mode_frac']:.3f} CF={v['cf_mode_frac']:.3f} "
            f"other={v['other_frac']:.3f} n={v['n']}",
            flush=True,
        )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
