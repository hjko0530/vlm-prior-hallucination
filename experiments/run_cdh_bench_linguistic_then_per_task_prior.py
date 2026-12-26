#!/usr/bin/env python3
"""Linguistic-first, then per-question prior ranking.

Protocol (user-specified)
-------------------------
1. Shared linguistic heads (GLOBAL):
   - Stage-1: image-detached (low CS+Gauss last→image attn)
   - High cross_setting AND high cross_task (shared across questions)
   → one fixed linguistic set for all tasks

2. Prior heads (PER QUESTION):
   - Same image-detached pool
   - Rank by high cohesion across settings {CS, CF, Gauss, no_img}
     for THAT question only
   - Remove any head already in the linguistic set
   → task-specific prior candidates

Default cohesion: l2_inv = 1 / (1 + mean ||v_i - centroid||)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_head_prior_linguistic_rank import (  # noqa: E402
    ATTN_DEFAULT,
    OUT_DEFAULT,
    VECTORS_DEFAULT,
    aggregate_image_mass,
    cluster_cohesion,
    cross_axes_from_vectors,
    head_key,
    load_attn_by_pair_task,
    rank_heads,
    zscore,
)

SIM_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/pair_head_sims_4cond.jsonl"


def per_question_setting_cohesion(
    vectors: np.ndarray, method: str = "l2_inv"
) -> np.ndarray:
    """[N, L, H] cohesion of the 4 setting vectors for each question."""
    n_inst, _, nL, nH, _ = vectors.shape
    out = np.zeros((n_inst, nL, nH), dtype=np.float64)
    for i in range(n_inst):
        for L in range(nL):
            for h in range(nH):
                v4 = vectors[i, :, L, h, :].astype(np.float64)
                out[i, L, h] = cluster_cohesion(v4, method)
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attn_jsonl", type=Path, default=ATTN_DEFAULT)
    p.add_argument("--sim_jsonl", type=Path, default=SIM_DEFAULT)
    p.add_argument("--vectors_npz", type=Path, default=VECTORS_DEFAULT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--pair_limit", type=int, default=50)
    p.add_argument("--img_detach_pct", type=float, default=25.0)
    p.add_argument("--cohesion_method", default="l2_inv",
                   choices=("dir_R", "l2_inv", "l2_inv_unit", "norm_cv", "abs_dir_R"))
    p.add_argument("--min_layer", type=int, default=10)
    p.add_argument("--min_mean_norm", type=float, default=0.01)
    p.add_argument("--linguistic_top_k", type=int, default=20)
    p.add_argument("--prior_top_k", type=int, default=10)
    p.add_argument("--ling_set_pct", type=float, default=50.0,
                   help="Among active heads, keep top this %% of linguistic score as linguistic set")
    p.add_argument("--residual_shared_frac", type=float, default=0.5,
                   help="Heads in prior top-3 on at least this fraction of questions → residual shared")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.vectors_npz.is_file():
        raise SystemExit(f"Need vectors at {args.vectors_npz} (run --extract_vectors first)")

    attn = load_attn_by_pair_task(args.attn_jsonl, args.pair_limit)
    data = np.load(args.vectors_npz, allow_pickle=False)
    vectors = data["vectors"].astype(np.float32)
    meta = json.loads(str(data["meta"]))
    # np may store meta as 0-d array
    if not isinstance(meta, list):
        meta = json.loads(data["meta"].item() if hasattr(data["meta"], "item") else str(data["meta"]))

    nL, nH = vectors.shape[2], vectors.shape[3]
    cs_img, g_img, pooled_img = aggregate_image_mass(attn)
    pct = np.percentile(pooled_img.reshape(-1), args.img_detach_pct)
    img_detach = pooled_img <= pct

    cross_set, cross_task, mean_norm = cross_axes_from_vectors(
        vectors, method=args.cohesion_method
    )
    active = img_detach & (mean_norm >= args.min_mean_norm)
    # layer floor
    layer_ok = np.zeros_like(active)
    layer_ok[args.min_layer :] = True
    active = active & layer_ok

    # ---- Step 1: shared linguistic ----
    z_set = zscore(cross_set)
    z_task = zscore(cross_task)
    z_img = zscore(-pooled_img)
    ling_score = z_img + z_set + z_task
    ling_score_masked = ling_score.copy()
    ling_score_masked[~active] = -np.inf

    ling_ranked = rank_heads(
        ling_score, mask=active, top_k=args.linguistic_top_k, min_layer=args.min_layer
    )
    # Linguistic set = top ling_set_pct of active heads by linguistic score
    active_flat = ling_score_masked.reshape(-1)
    finite = active_flat[np.isfinite(active_flat)]
    thr = float(np.percentile(finite, 100.0 - args.ling_set_pct)) if finite.size else 0.0
    linguistic_mask = active & (ling_score >= thr)
    linguistic_heads = [
        head_key(L, h)
        for L in range(nL)
        for h in range(nH)
        if linguistic_mask[L, h]
    ]

    # ---- Step 2: per-question prior = high setting cohesion − linguistic ----
    per_q = per_question_setting_cohesion(vectors, args.cohesion_method)
    prior_pool = active & (~linguistic_mask)

    per_task_priors = []
    hit = {}
    for i, m in enumerate(meta):
        score = per_q[i].copy()
        score[~prior_pool] = -np.inf
        ranked = rank_heads(
            score, mask=prior_pool, top_k=args.prior_top_k, min_layer=args.min_layer
        )
        row = {
            "pair_id": m["pair_id"],
            "task": m["task"],
            "prior_top": [
                {
                    "head": r["head"],
                    "layer": r["layer"],
                    "head_idx": r["head_idx"],
                    "setting_cohesion": float(per_q[i, r["layer"], r["head_idx"]]),
                    "global_cross_setting": float(cross_set[r["layer"], r["head_idx"]]),
                    "global_cross_task": float(cross_task[r["layer"], r["head_idx"]]),
                    "img_pooled": float(pooled_img[r["layer"], r["head_idx"]]),
                }
                for r in ranked
            ],
        }
        per_task_priors.append(row)
        for r in ranked[:3]:
            hit[r["head"]] = hit.get(r["head"], 0) + 1

    # How often does a prior head appear across questions? (should be low if task-specific)
    n_inst = len(meta)
    prior_hit_freq = sorted(
        [{"head": k, "hit_count": c, "hit_frac": round(c / n_inst, 4)} for k, c in hit.items()],
        key=lambda d: -d["hit_count"],
    )
    # Residual shared: still top-3 on many questions after linguistic removal
    residual_shared = {d["head"] for d in prior_hit_freq if d["hit_frac"] >= args.residual_shared_frac}
    for row in per_task_priors:
        row["prior_task_specific"] = [
            h for h in row["prior_top"] if h["head"] not in residual_shared
        ]

    summary = {
        "protocol": (
            "1) linguistic = image-detached + high global cross_setting + cross_task; "
            "2) per-question prior = high setting cohesion on that question, "
            "excluding linguistic set; "
            "3) residual_shared = heads still in top-3 on ≥ residual_shared_frac of questions "
            "(quasi-linguistic) also removed → prior_task_specific"
        ),
        "cohesion_method": args.cohesion_method,
        "img_detach_pct": args.img_detach_pct,
        "n_img_detached": int(img_detach.sum()),
        "n_active": int(active.sum()),
        "n_linguistic_set": len(linguistic_heads),
        "ling_set_pct": args.ling_set_pct,
        "linguistic_score_threshold": thr,
        "linguistic_top": ling_ranked,
        "linguistic_set": sorted(
            linguistic_heads, key=lambda s: (int(s[1 : s.index("H")]), int(s.split("H")[1]))
        ),
        "residual_shared_frac": args.residual_shared_frac,
        "residual_shared": sorted(residual_shared),
        "prior_hit_freq_top30": prior_hit_freq[:30],
        "per_task_priors": per_task_priors,
        "sticky6_preview": [
            r
            for r in per_task_priors
            if (r["pair_id"], r["task"])
            in {
                ("Pair 3", "qa"),
                ("Pair 6", "qa"),
                ("Pair 8", "qa"),
                ("Pair 11", "qa"),
                ("Pair 13", "qa"),
                ("Pair 1", "mc"),
            }
        ],
    }

    out = args.out_dir / "linguistic_then_per_task_prior.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    print(f"Linguistic set size: {len(linguistic_heads)} / {int(active.sum())} active")
    print("Linguistic top-10:")
    for r in ling_ranked[:10]:
        print(
            f"  {r['head']:8s}  set={cross_set[r['layer'], r['head_idx']]:.3f}  "
            f"task={cross_task[r['layer'], r['head_idx']]:.3f}"
        )
    print("\nPrior hit frequency (should be low if task-specific) top-10:")
    for d in prior_hit_freq[:10]:
        print(f"  {d['head']:8s}  hits={d['hit_count']}/{n_inst} ({d['hit_frac']})")
    print(f"\nResidual shared (hit≥{args.residual_shared_frac}): {sorted(residual_shared)}")
    print("\nSticky-6 task-specific prior (after residual filter):")
    for r in summary["sticky6_preview"]:
        tops = ", ".join(
            f"{h['head']}({h['setting_cohesion']:.3f})"
            for h in r["prior_task_specific"][:5]
        )
        print(f"  {r['pair_id']} {r['task']}: {tops}")


if __name__ == "__main__":
    main()
