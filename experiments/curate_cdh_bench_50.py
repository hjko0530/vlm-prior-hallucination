#!/usr/bin/env python3
"""Curate CDH-Bench subset: vision-faithful + blind-commonsense pairs.

Selection criteria (per pair, both qa and mc by default):
  1. Clear CS correct AND clear CF correct (baseline_clear)
  2. Gauss480 pred == commonsense GT (both sides)
  3. no_img pred == commonsense GT (both sides)

Writes:
  - curated_benchmark.jsonl  (full item records)
  - curated_pairs.json       (metadata + per-task checks)
  - curated_pair_ids.txt
"""
from __future__ import annotations

import argparse
import os
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

CDH_ROOT = Path(os.environ.get("CDH_ROOT", HERE.parent / "data" / "CDH-Bench"))
CLEAR_JSONL = HERE.parent / "outputs" / "qwen25_cdh_clear_minus_gauss_L27_g2_s480_cot_desc100w/pair_results.jsonl"
GAUSS_JSONL = HERE.parent / "outputs" / "qwen25_cdh_gauss480_prior_cot_desc100w/pair_results.jsonl"
NOIMG_JSONL = HERE.parent / "outputs" / "qwen25_cdh_no_img_prior_cot_desc100w/pair_results.jsonl"
OUT_DEFAULT = (HERE.parent / "outputs" / "cdh_bench" / "curated" / "qwen25_desc100w_vision50")


def cs_gt(item: dict, task: str) -> str:
    if task == "qa":
        return str(item["direct_qa"]["commonsense_gt"]).strip().lower()
    return str(item["multiple_choice"]["commonsense_gt"]).strip().upper()


def load_index(path: Path, config: str | None = None) -> dict:
    idx = {}
    if not path.exists():
        return idx
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if config is not None and r.get("config") != config:
            continue
        idx[(r["pair_id"], r["task"], r["side"])] = r
    return idx


def check_pair(
    pid: str,
    item: dict,
    clear_i: dict,
    gauss_i: dict,
    noimg_i: dict,
    tasks: tuple[str, ...],
) -> tuple[bool, dict]:
    detail = {"pair_id": pid, "category": item["category"], "tasks": {}}
    ok = True
    for task in tasks:
        gt = cs_gt(item, task)
        rec = {"commonsense_gt": gt, "checks": {}}
        cs = clear_i.get((pid, task, "commonsense"))
        cf = clear_i.get((pid, task, "counterfactual"))
        rec["checks"]["clear_cs"] = bool(cs and cs.get("correct"))
        rec["checks"]["clear_cf"] = bool(cf and cf.get("correct"))
        rec["clear_preds"] = {
            "cs": cs.get("pred") if cs else None,
            "cf": cf.get("pred") if cf else None,
        }
        gauss_ok = all(
            gauss_i.get((pid, task, s), {}).get("pred") == gt
            for s in ("commonsense", "counterfactual")
        )
        rec["checks"]["gauss_commonsense"] = gauss_ok
        rec["gauss_pred"] = gauss_i.get((pid, task, "commonsense"), {}).get("pred")
        noimg_ok = all(
            noimg_i.get((pid, task, s), {}).get("pred") == gt
            for s in ("commonsense", "counterfactual")
        )
        rec["checks"]["no_img_commonsense"] = noimg_ok
        rec["no_img_pred"] = noimg_i.get((pid, task, "commonsense"), {}).get("pred")
        rec["pass"] = all(rec["checks"].values())
        detail["tasks"][task] = rec
        ok = ok and rec["pass"]
    detail["pass"] = ok
    return ok, detail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--clear_jsonl", type=Path, default=CLEAR_JSONL)
    p.add_argument("--gauss_jsonl", type=Path, default=GAUSS_JSONL)
    p.add_argument("--noimg_jsonl", type=Path, default=NOIMG_JSONL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument(
        "--balance_categories",
        action="store_true",
        help="Try to balance across CDH categories when selecting 50",
    )
    args = p.parse_args()

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ]
    by_id = {it["pair_id"]: it for it in items}

    clear_i = load_index(args.clear_jsonl, "baseline_clear")
    gauss_i = load_index(args.gauss_jsonl, "gauss480")
    noimg_i = load_index(args.noimg_jsonl, "no_img")

    candidates = []
    for item in items:
        pid = item["pair_id"]
        ok, detail = check_pair(pid, item, clear_i, gauss_i, noimg_i, tuple(args.tasks))
        if ok:
            candidates.append(detail)

    # sort by pair number for reproducibility
    candidates.sort(key=lambda d: int(d["pair_id"].split()[-1]))

    if args.balance_categories and len(candidates) > args.limit:
        selected = []
        per_cat = Counter()
        target = max(1, args.limit // 3)
        # round-robin by category
        by_cat: dict[str, list] = {}
        for c in candidates:
            by_cat.setdefault(c["category"], []).append(c)
        while len(selected) < args.limit:
            progressed = False
            for cat in sorted(by_cat):
                if per_cat[cat] < target and by_cat[cat]:
                    selected.append(by_cat[cat].pop(0))
                    per_cat[cat] += 1
                    progressed = True
                    if len(selected) >= args.limit:
                        break
            if not progressed:
                break
        # fill remainder in order
        for c in candidates:
            if len(selected) >= args.limit:
                break
            if c not in selected:
                selected.append(c)
        candidates_sel = selected[: args.limit]
    else:
        candidates_sel = candidates[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sel_ids = [c["pair_id"] for c in candidates_sel]
    with (args.out_dir / "curated_benchmark.jsonl").open("w") as f:
        for pid in sel_ids:
            f.write(json.dumps(by_id[pid], ensure_ascii=False) + "\n")
    (args.out_dir / "curated_pair_ids.txt").write_text("\n".join(sel_ids) + "\n")
    manifest = {
        "protocol": (
            "Qwen2.5-VL-7B desc100w prompt. Pair must pass: clear CS+CF correct; "
            "Gauss480 and no_img pred == commonsense GT (qa+mc)."
        ),
        "n_total_candidates": len(candidates),
        "n_selected": len(candidates_sel),
        "tasks_required": args.tasks,
        "category_counts": dict(Counter(c["category"] for c in candidates_sel)),
        "pairs": candidates_sel,
        "all_candidates_category_counts": dict(
            Counter(c["category"] for c in candidates)
        ),
    }
    (args.out_dir / "curated_pairs.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )

    print(f"Candidates passing all checks: {len(candidates)}/300")
    print(f"Selected: {len(candidates_sel)} -> {args.out_dir}")
    print("Selected categories:", manifest["category_counts"])
    for c in candidates_sel[:5]:
        print(f"  {c['pair_id']} ({c['category']})")
    if len(candidates_sel) < args.limit:
        print(f"WARNING: only {len(candidates_sel)} pairs available (wanted {args.limit})")


if __name__ == "__main__":
    main()
