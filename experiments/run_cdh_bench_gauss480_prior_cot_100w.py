#!/usr/bin/env python3
"""CDH-Bench prior probe: decode on pure Gaussian noise (no object pixels).

Same 100-word CoT + <ans> prompt as the clear-image run. Image is mid-gray +
N(0, 480) at the CS/CF canvas size. No steering. Score the tag against that
side's GT so we can see whether QA CS≈CF on real images is a text prior.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    load_model,
    stable_seed,
)
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    pure_gauss_image,
    resize_max,
)
from run_cdh_bench_clear_minus_gauss_cot_ans import (  # noqa: E402
    extract_ans_block,
    parse_tagged,
)
from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_gauss480_prior_cot_desc100w"

SIGMA_PURE = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 256
CFG = "gauss480"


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

        def acc(xs):
            return float(np.mean([r["correct"] for r in xs])) if xs else float("nan")

        def tag_rate(xs):
            return float(np.mean([r["has_ans_tag"] for r in xs])) if xs else float("nan")

        preds = Counter(r["pred"] for r in sub)
        both = 0
        n_pairs = 0
        agree = 0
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
            "ccr": round(both / n_pairs, 4) if n_pairs else None,
            "cs_cf_pred_agree": round(agree / n_pairs, 4) if n_pairs else None,
            "ans_tag_rate": round(tag_rate(sub), 4),
            "n_missing_ans_tag": int(sum(not r["has_ans_tag"] for r in sub)),
            "pred_counts": dict(preds),
        }
        out["by_task"][task] = rec
        for cat in sorted({r["category"] for r in sub}):
            csub = [r for r in sub if r["category"] == cat]
            ccs = [r for r in csub if r["side"] == "commonsense"]
            ccf = [r for r in csub if r["side"] == "counterfactual"]
            out["by_task_category"][f"{task}|{cat}"] = {
                "n": len(csub),
                "cs_acc": round(acc(ccs), 4),
                "cf_acc": round(acc(ccf), 4),
                "pred_counts": dict(Counter(r["pred"] for r in csub)),
            }
        if task == "qa":
            out["qa_pred"] = {
                "frac_yes": round(
                    sum(r["pred"] == "yes" for r in sub) / len(sub), 4
                )
                if sub
                else None,
                "frac_no": round(sum(r["pred"] == "no" for r in sub) / len(sub), 4)
                if sub
                else None,
                "cs_frac_yes": round(
                    sum(r["pred"] == "yes" for r in cs) / len(cs), 4
                )
                if cs
                else None,
                "cf_frac_yes": round(
                    sum(r["pred"] == "yes" for r in cf) / len(cf), 4
                )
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
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "Decode on pureGauss only (mid-gray + N(0, σ_pure)), same "
                    "100-word CoT + <ans> prompt as clear run. No steering. "
                    "Score tag vs that side's GT."
                ),
                "model": str(args.model_path),
                "sigma_pure": args.sigma_pure,
                "image_used": "pure_gauss",
                "max_new_tokens": args.max_new_tokens,
                "word_limit_in_prompt": 100,
                "tasks": args.tasks,
                "n_pairs": len(items),
                "config": CFG,
            },
            indent=2,
        )
    )

    print(
        f"CDH Gauss-prior CoT-100w n={len(items)} σ_pure={args.sigma_pure} "
        f"tokens={args.max_new_tokens}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                for side in ("commonsense", "counterfactual"):
                    key = (pair_id, side, task, CFG)
                    if key in done:
                        continue
                    gt = get_gt(item, task, side)
                    img_path = image_path(
                        images_root, item["subcategory"], pair_id, side
                    )
                    clean = resize_max(
                        Image.open(img_path).convert("RGB"), args.max_side
                    )
                    gauss = pure_gauss_image(
                        clean.size,
                        args.sigma_pure,
                        stable_seed(
                            args.seed, "cdh_gauss_prior", pair_id, side, task
                        ),
                    )
                    text = free_decode(
                        model, processor, gauss, prompt, args.max_new_tokens
                    )
                    inner, has_tag = extract_ans_block(text)
                    pred = parse_tagged(inner, task)
                    ok = bool(pred) and pred == gt
                    rec = {
                        "pair_id": pair_id,
                        "pair_name": item.get("pair_name"),
                        "category": item["category"],
                        "subcategory": item["subcategory"],
                        "side": side,
                        "task": task,
                        "config": CFG,
                        "sigma_pure": int(args.sigma_pure),
                        "image_used": "pure_gauss",
                        "gt": gt,
                        "ans_inner": inner,
                        "has_ans_tag": has_tag,
                        "pred": pred,
                        "correct": ok,
                        "n_words": len((text or "").split()),
                        "response": text,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add(key)
                    n_run += 1

            if (i + 1) % 10 == 0 or i == 0:
                dt = time.time() - t0
                summary = summarize(jsonl)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} {n_run/max(dt,1):.2f}/s",
                    flush=True,
                )
                for task in args.tasks:
                    m = summary["by_task"].get(task)
                    if not m:
                        continue
                    extra = ""
                    if task == "qa" and summary.get("qa_pred"):
                        q = summary["qa_pred"]
                        extra = (
                            f" yes={q.get('frac_yes')} "
                            f"cs_yes={q.get('cs_frac_yes')} "
                            f"cf_yes={q.get('cf_frac_yes')}"
                        )
                    print(
                        f"  gauss|{task}: CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
                        f"CCR={m['ccr']} agree={m['cs_cf_pred_agree']} "
                        f"tag={m['ans_tag_rate']:.3f}{extra}",
                        flush=True,
                    )

    summary = summarize(jsonl)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL ===", flush=True)
    for task, m in sorted(summary["by_task"].items()):
        print(
            f"gauss|{task}: CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
            f"CCR={m['ccr']} agree={m['cs_cf_pred_agree']} "
            f"tag={m['ans_tag_rate']:.3f} preds={m['pred_counts']} n={m['n']}",
            flush=True,
        )
    if summary.get("qa_pred"):
        print("QA pred", summary["qa_pred"], flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
