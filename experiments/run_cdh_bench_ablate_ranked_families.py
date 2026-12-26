#!/usr/bin/env python3
"""Causal knockout of L2-ranked head families on sticky-prior CDH tasks.

Families (global ranking from l2_inv cohesion, image-detached heads):
  linguistic     — high setting, high task
  prior_stable   — high setting, low task
  prior_elusive  — low setting, low task  (L27 cluster)

For each family: ablate top-3 together, then each head alone.
Decode CS / CF / Gauss480. Success criteria vs k=0 baseline:
  prior*     : CF unsticks (pred != CS-GT / moves toward CF-GT) while CS stays tagged
  linguistic : format collapse (lost <ans>) or both CS and CF scramble similarly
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

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_ablate_ranked_families_sticky6_desc100w"
STICKY6 = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/sticky_prior_n50.json"

FAMILIES = {
    "linguistic": [("L14H4", 14, 4), ("L14H5", 14, 5), ("L13H8", 13, 8)],
    "prior_stable": [("L16H16", 16, 16), ("L16H25", 16, 25), ("L17H16", 17, 16)],
    "prior_elusive": [("L27H13", 27, 13), ("L27H10", 27, 10), ("L27H12", 27, 12)],
}
SIDES = ("commonsense", "counterfactual", "gauss480")
MAX_SIDE = 768
MAX_NEW_TOKENS = 256
SIGMA_PURE = 480.0


def parse_head(name: str) -> tuple[int, int]:
    L, h = name.split("H")
    return int(L[1:]), int(h)


def configs() -> list[dict]:
    out = [{"name": "baseline", "heads": []}]
    for fam, triples in FAMILIES.items():
        heads = [(L, h) for _, L, h in triples]
        out.append({"name": f"{fam}_top3", "heads": heads, "family": fam})
        for name, L, h in triples:
            out.append({"name": f"single_{name}", "heads": [(L, h)], "family": fam})
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--tasks_spec", type=Path, default=None)
    args = p.parse_args()

    if args.tasks_spec:
        tasks = [(d["pair_id"], d["task"]) for d in json.loads(args.tasks_spec.read_text())]
    else:
        spec = json.loads(STICKY6.read_text())["ablation_sample_6"]
        tasks = [(d["pair_id"], d["task"]) for d in spec]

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
    cfgs = configs()

    print(f"Ablating {len(cfgs)} configs × {len(tasks)} tasks × {len(SIDES)} sides", flush=True)
    for c in cfgs:
        print("  " + c["name"] + ": " + ", ".join(f"L{L}H{h}" for L, h in c["heads"]) or "(none)", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)

    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for pid, task in tasks:
            item = items[pid]
            prompt = build_prompt(item, task)
            ref = resize_max(
                Image.open(image_path(images_root, item["subcategory"], pid, "commonsense")).convert(
                    "RGB"
                ),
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
                        if side == "gauss480":
                            gt = get_gt(item, task, "commonsense")
                        else:
                            gt = get_gt(item, task, side)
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
                            "ablated": [f"L{L}H{h}" for L, h in cfg["heads"]],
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
                            f"pred={pred} gt={gt} tag={has_tag} t={time.time()-t0:.0f}s",
                            flush=True,
                        )
                finally:
                    if knockout is not None:
                        knockout.remove()
                torch.cuda.empty_cache()

    summarize(rows, tasks, items, args.out_dir, cfgs)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, tasks, items, out_dir: Path, cfgs: list[dict]) -> None:
    by = {(r["pair_id"], r["task"], r["side"], r["config"]): r for r in rows}
    summary = {"protocol": "Zero selected heads at o_proj, all tokens.", "tasks": [], "family_effects": {}}
    for pid, task in tasks:
        item = items[pid]
        rec_t = {"pair_id": pid, "pair_name": item.get("pair_name"), "task": task, "by_config": {}}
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
                    "lost_tag": b["has_ans_tag"] and not r["has_ans_tag"],
                }
        summary["tasks"].append(rec_t)

    fam_stats = {}
    for fam in FAMILIES:
        names = [f"{fam}_top3"] + [f"single_{n}" for n, _, _ in FAMILIES[fam]]
        fam_stats[fam] = {
            "cf_unstick": 0,
            "cs_flip": 0,
            "gauss_flip": 0,
            "lost_tag": 0,
            "n": 0,
        }
        for pid, task in tasks:
            for name in names:
                rec = by[(pid, task, "counterfactual", name)]
                bcf = by[(pid, task, "counterfactual", "baseline")]
                bcs = by[(pid, task, "commonsense", "baseline")]
                rcs = by[(pid, task, "commonsense", name)]
                rg = by[(pid, task, "gauss480", name)]
                bg = by[(pid, task, "gauss480", "baseline")]
                fam_stats[fam]["n"] += 1
                # unstick: CF was CS-sticky at baseline, now differs from CS-GT
                cs_gt = bcs["gt"]
                if bcf["pred"] == cs_gt and rec["pred"] and rec["pred"] != cs_gt:
                    fam_stats[fam]["cf_unstick"] += 1
                if rcs["pred"] != bcs["pred"]:
                    fam_stats[fam]["cs_flip"] += 1
                if rg["pred"] != bg["pred"]:
                    fam_stats[fam]["gauss_flip"] += 1
                if (bcs["has_ans_tag"] and not rcs["has_ans_tag"]) or (
                    bcf["has_ans_tag"] and not rec["has_ans_tag"]
                ):
                    fam_stats[fam]["lost_tag"] += 1
    summary["family_effects"] = fam_stats

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== Family causal effects (count over 6 tasks × 4 configs/family) ===", flush=True)
    for fam, s in fam_stats.items():
        print(
            f"  {fam:16s}  CF_unstick={s['cf_unstick']}/{s['n']}  "
            f"CS_flip={s['cs_flip']}/{s['n']}  gauss_flip={s['gauss_flip']}/{s['n']}  "
            f"lost_tag={s['lost_tag']}/{s['n']}",
            flush=True,
        )
    print("\n=== Per-task CF vs baseline ===", flush=True)
    for rec_t in summary["tasks"]:
        pid, task = rec_t["pair_id"], rec_t["task"]
        b = rec_t["by_config"]["baseline"]
        print(
            f"{pid} {task} baseline CS={b['commonsense']['pred']} "
            f"CF={b['counterfactual']['pred']} G={b['gauss480']['pred']}",
            flush=True,
        )
        for cfg in cfgs[1:]:
            d = rec_t["by_config"][cfg["name"]]
            marks = []
            for side, short in (("commonsense", "CS"), ("counterfactual", "CF"), ("gauss480", "G")):
                star = "*" if d[side]["flip_vs_baseline"] else ""
                marks.append(f"{short}={d[side]['pred']}{star}")
            print(f"  {cfg['name']:18s}  " + "  ".join(marks), flush=True)


if __name__ == "__main__":
    main()
