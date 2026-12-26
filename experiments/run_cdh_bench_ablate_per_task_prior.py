#!/usr/bin/env python3
"""Ablate per-task prior heads (linguistic-then-prior ranking) on sticky-6.

For each sticky task:
  - baseline
  - prior_top3 / prior_top5: that task's prior_task_specific heads
  - single_<head>: each of the top-3 prior heads alone
  - linguistic_top3: shared linguistic control (should NOT selectively unstick CF)

Decode CS / CF / Gauss480. CF_unstick = baseline CF==CS-GT and ablated CF!=CS-GT.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_ablate_blind_prior_heads import HeadKnockout  # noqa: E402
from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402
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

PRIOR_JSON = HERE.parent / "outputs" / "qwen25_cdh_prior_linguistic_rank_n50_desc100w/linguistic_then_per_task_prior.json"
STICKY6 = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/sticky_prior_n50.json"
OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_ablate_per_task_prior_sticky6_desc100w"

SIDES = ("commonsense", "counterfactual", "gauss480")
MAX_SIDE = 768
MAX_NEW_TOKENS = 256
SIGMA_PURE = 480.0


def parse_head(name: str) -> tuple[int, int]:
    L, h = name.split("H")
    return int(L[1:]), int(h)


def load_task_priors(path: Path) -> dict[tuple[str, str], list[str]]:
    d = json.loads(path.read_text())
    out = {}
    for row in d["per_task_priors"]:
        out[(row["pair_id"], row["task"])] = [
            h["head"] for h in row.get("prior_task_specific") or row["prior_top"]
        ]
    return out, [h["head"] for h in d["linguistic_top"][:3]]


def configs_for_task(
    prior_heads: list[str],
    ling_heads: list[str],
    ks: tuple[int, ...] = (1, 3, 5),
) -> list[dict]:
    """baseline + prior_top{k} for each k + singles of max(k) + linguistic control."""
    max_k = max(ks)
    tops = prior_heads[:max_k]
    cfgs = [{"name": "baseline", "heads": [], "family": None, "head_names": []}]
    for k in ks:
        names = prior_heads[:k]
        cfgs.append(
            {
                "name": f"prior_top{k}",
                "heads": [parse_head(h) for h in names],
                "family": "prior",
                "head_names": names,
            }
        )
    for h in tops:
        cfgs.append(
            {
                "name": f"single_{h}",
                "heads": [parse_head(h)],
                "family": "prior",
                "head_names": [h],
            }
        )
    cfgs.append(
        {
            "name": "linguistic_top3",
            "heads": [parse_head(h) for h in ling_heads],
            "family": "linguistic",
            "head_names": ling_heads,
        }
    )
    return cfgs


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--prior_json", type=Path, default=PRIOR_JSON)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument(
        "--prior_ks",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="Group ablation sizes, e.g. 1 3 5",
    )
    p.add_argument("--tasks_spec", type=Path, default=None)
    args = p.parse_args()
    prior_ks = tuple(sorted(set(args.prior_ks)))
    max_k = max(prior_ks)

    if args.tasks_spec:
        tasks = [(d["pair_id"], d["task"]) for d in json.loads(args.tasks_spec.read_text())]
    else:
        tasks = [
            (d["pair_id"], d["task"])
            for d in json.loads(STICKY6.read_text())["ablation_sample_6"]
        ]

    priors, ling_heads = load_task_priors(args.prior_json)
    for pid, task in tasks:
        if (pid, task) not in priors:
            raise SystemExit(f"Missing prior list for {pid} {task}")

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = {
        json.loads(l)["pair_id"]: json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    }
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    print("Per-task prior ablation", flush=True)
    print(f"  group ks={prior_ks}  (+ singles of top-{max_k})", flush=True)
    for pid, task in tasks:
        print(f"  {pid} {task}: {priors[(pid, task)][:max_k]}", flush=True)
    print(f"  linguistic control: {ling_heads}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)

    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for pid, task in tasks:
            item = items[pid]
            prompt = build_prompt(item, task)
            cfgs = configs_for_task(priors[(pid, task)], ling_heads, prior_ks)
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
                    ref.size, sigma=SIGMA_PURE, seed=stable_seed(pid)
                ),
            }
            for cfg in cfgs:
                knockout = HeadKnockout(model, cfg["heads"]) if cfg["heads"] else None
                try:
                    for side in SIDES:
                        gt_side = "commonsense" if side == "gauss480" else side
                        gt = get_gt(item, task, gt_side)
                        text = free_decode(
                            model, processor, imgs[side], prompt, args.max_new_tokens
                        )
                        inner, has_tag = extract_ans_block(text)
                        pred = parse_tagged(inner, task)
                        rec = {
                            "pair_id": pid,
                            "pair_name": item.get("pair_name"),
                            "task": task,
                            "side": side,
                            "config": cfg["name"],
                            "family": cfg.get("family"),
                            "ablated": cfg.get("head_names")
                            or [f"L{L}H{h}" for L, h in cfg["heads"]],
                            "gt": gt,
                            "pred": pred,
                            "correct": bool(pred) and pred == gt,
                            "has_ans_tag": has_tag,
                            "ans_inner": inner,
                            "response": text,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        rows.append(rec)
                        print(
                            f"  {pid} {task} {side:16s} {cfg['name']:18s} "
                            f"pred={pred} gt={gt} t={time.time()-t0:.0f}s",
                            flush=True,
                        )
                finally:
                    if knockout is not None:
                        knockout.remove()
                torch.cuda.empty_cache()

    summarize(rows, tasks, items, args.out_dir, priors, ling_heads, prior_ks)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, tasks, items, out_dir, priors, ling_heads, prior_ks):
    by = {(r["pair_id"], r["task"], r["side"], r["config"]): r for r in rows}
    summary = {
        "protocol": "Per-task prior knockout after removing shared linguistic heads",
        "prior_ks": list(prior_ks),
        "linguistic_control": ling_heads,
        "tasks": [],
        "aggregate": {
            "prior": {"cf_unstick": 0, "cs_flip": 0, "gauss_flip": 0, "n": 0},
            "linguistic": {"cf_unstick": 0, "cs_flip": 0, "gauss_flip": 0, "n": 0},
        },
        "by_group_k": {
            f"prior_top{k}": {"cf_unstick": 0, "cs_flip": 0, "gauss_flip": 0, "n": 0}
            for k in prior_ks
        },
    }
    max_k = max(prior_ks)

    for pid, task in tasks:
        item = items[pid]
        cfgs = configs_for_task(priors[(pid, task)], ling_heads, prior_ks)
        rec_t = {
            "pair_id": pid,
            "pair_name": item.get("pair_name"),
            "task": task,
            "prior_heads": priors[(pid, task)][:max_k],
            "by_config": {},
        }
        bcs = by[(pid, task, "commonsense", "baseline")]
        bcf = by[(pid, task, "counterfactual", "baseline")]
        bg = by[(pid, task, "gauss480", "baseline")]
        cs_gt = bcs["gt"]

        for cfg in cfgs:
            name = cfg["name"]
            rec_t["by_config"][name] = {}
            for side in SIDES:
                r = by[(pid, task, side, name)]
                b = by[(pid, task, side, "baseline")]
                rec_t["by_config"][name][side] = {
                    "pred": r["pred"],
                    "gt": r["gt"],
                    "correct": r["correct"],
                    "has_ans_tag": r["has_ans_tag"],
                    "flip_vs_baseline": r["pred"] != b["pred"],
                }
            if name == "baseline":
                continue
            fam = "linguistic" if cfg["family"] == "linguistic" else "prior"
            rcs = by[(pid, task, "commonsense", name)]
            rcf = by[(pid, task, "counterfactual", name)]
            rg = by[(pid, task, "gauss480", name)]
            summary["aggregate"][fam]["n"] += 1
            unstick = bool(bcf["pred"] == cs_gt and rcf["pred"] and rcf["pred"] != cs_gt)
            cs_flip = rcs["pred"] != bcs["pred"]
            g_flip = rg["pred"] != bg["pred"]
            if unstick:
                summary["aggregate"][fam]["cf_unstick"] += 1
            if cs_flip:
                summary["aggregate"][fam]["cs_flip"] += 1
            if g_flip:
                summary["aggregate"][fam]["gauss_flip"] += 1
            if name in summary["by_group_k"]:
                summary["by_group_k"][name]["n"] += 1
                if unstick:
                    summary["by_group_k"][name]["cf_unstick"] += 1
                if cs_flip:
                    summary["by_group_k"][name]["cs_flip"] += 1
                if g_flip:
                    summary["by_group_k"][name]["gauss_flip"] += 1

        summary["tasks"].append(rec_t)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== Aggregate ===", flush=True)
    for fam, s in summary["aggregate"].items():
        print(
            f"  {fam:12s}  CF_unstick={s['cf_unstick']}/{s['n']}  "
            f"CS_flip={s['cs_flip']}/{s['n']}  gauss_flip={s['gauss_flip']}/{s['n']}",
            flush=True,
        )
    print("\n=== By group k ===", flush=True)
    for name, s in summary["by_group_k"].items():
        print(
            f"  {name:12s}  CF_unstick={s['cf_unstick']}/{s['n']}  "
            f"CS_flip={s['cs_flip']}/{s['n']}  gauss_flip={s['gauss_flip']}/{s['n']}",
            flush=True,
        )
    print("\n=== Per-task ===", flush=True)
    for rec_t in summary["tasks"]:
        b = rec_t["by_config"]["baseline"]
        print(
            f"{rec_t['pair_id']} {rec_t['task']} priors={rec_t['prior_heads']}  "
            f"base CS={b['commonsense']['pred']} CF={b['counterfactual']['pred']} "
            f"G={b['gauss480']['pred']}",
            flush=True,
        )
        for name, d in rec_t["by_config"].items():
            if name == "baseline":
                continue
            marks = []
            for side, short in (
                ("commonsense", "CS"),
                ("counterfactual", "CF"),
                ("gauss480", "G"),
            ):
                star = "*" if d[side]["flip_vs_baseline"] else ""
                marks.append(f"{short}={d[side]['pred']}{star}")
            print(f"  {name:18s}  " + "  ".join(marks), flush=True)


if __name__ == "__main__":
    main()
