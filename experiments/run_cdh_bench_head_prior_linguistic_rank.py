#!/usr/bin/env python3
"""Two-stage head ranking with cross-setting vs cross-task cohesion.

Terminology
-----------
* **Setting** (cross-setting): same question, different image input
  {CS, CF, Gauss480, no_img}.
* **Task** (cross-task): different questions (different CDH pairs / qa|mc).

For each head we measure whether last-token head outputs (pre o_proj) point in
a **shared direction** within clusters using *spherical cohesion*:

  R = || mean_i (v_i / ||v_i||) ||     # resultant length, in [0, 1]
  R = 1  → all vectors same direction
  R = 0  → directions cancel / spread on the sphere

This is better than raw variance for "same direction?" because it is rotation-
invariant and works for clusters of any size (not just pairs).

Stage 1 — image-unrelated filter
  Bottom img_detach_pct of mean(CS, Gauss) last→image attention.

Stage 2 — among image-detached heads (requires raw head vectors):
  cross_setting(L,H) = mean_q  R_q({v_{q,CS}, v_{q,CF}, v_{q,G}, v_{q,N}})
  cross_task(L,H)    = R({ c_q })  where c_q = normalize(mean_s v_{q,s})

  linguistic : high cross_setting AND high cross_task
  prior      : high cross_setting AND low cross_task

Fallback (cosine jsonl only): cross_setting ≈ mean of 6 pairwise setting cosines;
cross_task is NOT identifiable from cosines alone when cross_setting ≈ 1 — run
--extract_vectors first.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ATTN_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_attn_cs_cf_gauss_desc100w/attn_results.jsonl"
SIM_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/pair_head_sims_4cond.jsonl"
OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_prior_linguistic_rank_n50_desc100w"
VECTORS_DEFAULT = OUT_DEFAULT / "head_vectors_4cond_n50.npz"

SETTING_NAMES = ("commonsense", "counterfactual", "gauss480", "no_img")
SIM_KEYS = ("cs_cf", "cs_g", "cf_g", "cs_n", "cf_n", "g_n")
ATTN_CONDS = ("commonsense", "gauss480")


def head_key(L: int, H: int) -> str:
    return f"L{L}H{H}"


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    if s < 1e-8:
        return np.zeros_like(x)
    return (x - x.mean()) / s


def unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def resultant_length(vecs: np.ndarray) -> float:
    """Spherical cohesion: ||mean(unit vectors)|| in [0, 1]."""
    if vecs.shape[0] == 0:
        return 0.0
    u = unit_rows(vecs)
    return float(np.linalg.norm(u.mean(axis=0)))


def cluster_cohesion(vecs: np.ndarray, method: str = "dir_R") -> float:
    """Single-number cluster tightness / shared-structure score in (0, 1].

    Methods
    -------
    dir_R       Direction only: ||mean(unit v_i)||  (cosine geometry)
    l2_inv      Ambient L2: 1/(1 + mean_i ||v_i - centroid||)  (direction + magnitude)
    l2_inv_unit Unit-sphere chord: L2 tightness after normalizing each v_i
    norm_cv     Magnitude stability: 1/(1 + std(||v_i||)/mean(||v_i||))
    abs_dir_R   Direction of |v_i| pattern (sign-agnostic activation shape)
    """
    if vecs.shape[0] == 0:
        return 0.0
    if method == "dir_R":
        return resultant_length(vecs)
    if method == "l2_inv":
        c = vecs.mean(axis=0)
        d = np.linalg.norm(vecs - c, axis=1)
        return float(1.0 / (1.0 + d.mean()))
    if method == "l2_inv_unit":
        u = unit_rows(vecs)
        c = u.mean(axis=0)
        d = np.linalg.norm(u - c, axis=1)
        return float(1.0 / (1.0 + d.mean()))
    if method == "norm_cv":
        n = np.linalg.norm(vecs, axis=1)
        if float(n.mean()) < 1e-8:
            return 0.0
        cv = float(n.std() / n.mean())
        return float(1.0 / (1.0 + cv))
    if method == "abs_dir_R":
        return resultant_length(np.abs(vecs))
    raise ValueError(f"unknown cohesion method: {method}")


def cross_axes_from_vectors(
    vectors: np.ndarray,
    method: str = "dir_R",
    min_norm: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cross_setting & cross_task using chosen cluster cohesion."""
    n_inst, n_set, nL, nH, _ = vectors.shape
    cross_set = np.zeros((nL, nH), dtype=np.float64)
    cross_task = np.zeros((nL, nH), dtype=np.float64)
    mean_norm = np.zeros((nL, nH), dtype=np.float64)

    for L in range(nL):
        for h in range(nH):
            set_scores = []
            reps = []
            norms = []
            for i in range(n_inst):
                v4 = vectors[i, :, L, h, :].astype(np.float64)
                norms.append(float(np.linalg.norm(v4, axis=-1).mean()))
                set_scores.append(cluster_cohesion(v4, method))
                reps.append(v4.mean(axis=0))
            cross_set[L, h] = np.mean(set_scores)
            mean_norm[L, h] = np.mean(norms)
            good = [r for r in reps if np.linalg.norm(r) >= min_norm]
            cross_task[L, h] = cluster_cohesion(np.stack(good, axis=0), method) if len(good) >= 2 else (
                1.0 if len(good) == 1 else 0.0
            )
    return cross_set, cross_task, mean_norm


def cross_setting_and_task_from_vectors(
    vectors: np.ndarray,
    min_norm: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cross_setting and cross_task from [N, 4, L, H, D] (direction R only)."""
    return cross_axes_from_vectors(vectors, method="dir_R", min_norm=min_norm)


def load_attn_by_pair_task(
    attn_path: Path, pair_limit: int | None = None
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    seen_pairs: set[str] = set()
    with attn_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["pair_id"]
            if pair_limit is not None:
                if pid not in seen_pairs:
                    if len(seen_pairs) >= pair_limit:
                        continue
                    seen_pairs.add(pid)
            cond = r["condition"]
            if cond not in ATTN_CONDS:
                continue
            key = (pid, r["task"])
            mat = np.array(r["last_to_image_heads"], dtype=np.float64)
            out.setdefault(key, {})[cond] = mat
    return out


def aggregate_image_mass(
    attn: dict[tuple[str, str], dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cs_list, g_list = [], []
    for mats in attn.values():
        if "commonsense" in mats:
            cs_list.append(mats["commonsense"])
        if "gauss480" in mats:
            g_list.append(mats["gauss480"])
    cs_mean = np.mean(cs_list, axis=0)
    g_mean = np.mean(g_list, axis=0)
    pooled = 0.5 * (cs_mean + g_mean)
    return cs_mean, g_mean, pooled


def cross_setting_from_cosines(records: list[dict]) -> np.ndarray:
    """Proxy: mean of 6 pairwise setting cosines, averaged over questions."""
    nL, nH = records[0]["n_layers"], records[0]["n_heads"]
    acc = np.zeros((nL, nH), dtype=np.float64)
    for rec in records:
        vals = np.stack([np.array(rec["sim"][k], dtype=np.float64) for k in SIM_KEYS], axis=-1)
        acc += vals.mean(axis=-1)
    return acc / max(len(records), 1)


def quadrant_label(set_hi: bool, task_hi: bool) -> str:
    if set_hi and task_hi:
        return "linguistic"
    if set_hi and not task_hi:
        return "prior_stable"
    if not set_hi and task_hi:
        return "vision_generic"
    return "prior_elusive"


def geometry_panel(
    vectors: np.ndarray,
    pooled_img: np.ndarray,
    img_detach_mask: np.ndarray,
    min_layer: int = 10,
    min_mean_norm: float = 0.01,
) -> dict:
    """Compare cohesion metrics and assign 2×2 quadrants per head."""
    methods = ("dir_R", "l2_inv", "l2_inv_unit", "norm_cv", "abs_dir_R")
    nL, nH = vectors.shape[2], vectors.shape[3]
    _, _, mean_norm = cross_axes_from_vectors(vectors, "dir_R")
    active = img_detach_mask & (mean_norm >= min_mean_norm)

    # precompute all method axes once
    axes = {m: cross_axes_from_vectors(vectors, m) for m in methods}

    heads_out = []
    for L in range(min_layer, nL):
        for h in range(nH):
            if not active[L, h]:
                continue
            row = {"head": head_key(L, h), "img_pooled": float(pooled_img[L, h])}
            for m in methods:
                cs, ct, _ = axes[m]
                row[f"{m}_setting"] = float(cs[L, h])
                row[f"{m}_task"] = float(ct[L, h])
            heads_out.append(row)

    quadrants = {
        m: {"linguistic": [], "prior_stable": [], "vision_generic": [], "prior_elusive": []}
        for m in methods
    }
    for m in methods:
        sets = np.array([r[f"{m}_setting"] for r in heads_out])
        tasks = np.array([r[f"{m}_task"] for r in heads_out])
        sm, tm = float(np.median(sets)), float(np.median(tasks))
        for r in heads_out:
            quadrants[m][quadrant_label(r[f"{m}_setting"] >= sm, r[f"{m}_task"] >= tm)].append(
                r["head"]
            )

    watch = ["L27H10", "L27H12", "L27H13", "L17H16", "L16H25", "L26H11", "L24H17", "L26H17"]
    return {
        "methods": {
            "dir_R": "||mean unit vectors|| — direction only (cosine)",
            "l2_inv": "1/(1+mean||v-centroid||) — ambient L2 to geometric centroid",
            "l2_inv_unit": "L2 on unit vectors — chord distance on sphere",
            "norm_cv": "1/(1+CV(||v||)) — magnitude stability only",
            "abs_dir_R": "||mean unit |v||| — sign-agnostic activation pattern",
        },
        "quadrants": quadrants,
        "watch_heads": [r for r in heads_out if r["head"] in watch],
        "hard_prior_candidates": {m: quadrants[m]["prior_elusive"][:20] for m in methods},
    }


def rank_heads(
    score: np.ndarray,
    mask: np.ndarray | None = None,
    top_k: int = 30,
    min_layer: int = 0,
) -> list[dict]:
    nH = score.shape[1]
    flat = score.reshape(-1).copy()
    if mask is not None:
        flat[~mask.reshape(-1)] = -np.inf
    idx = np.argsort(flat)[::-1]
    out = []
    for fi in idx:
        if flat[fi] <= -np.inf / 2:
            continue
        L, h = divmod(int(fi), nH)
        if L < min_layer:
            continue
        out.append({"head": head_key(L, h), "layer": L, "head_idx": h, "score": float(flat[fi])})
        if len(out) >= top_k:
            break
    return out


def extract_vectors_npz(
    out_path: Path,
    pair_limit: int = 50,
    device: int = 0,
) -> Path:
    """Run model and save [N,4,L,H,D] head outputs for 4 settings."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402
    from run_cdh_bench_head_sim_4cond_perpair import extract_head_outputs_last  # noqa: E402
    from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
        CDH_ROOT,
        image_path,
        pure_gauss_image,
        resize_max,
    )
    from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, stable_seed  # noqa: E402

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    data_path = CDH_ROOT / "data" / "benchmark.jsonl"
    images_root = CDH_ROOT / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    items = items[:pair_limit]
    tasks = ("qa", "mc")
    sigma = 480.0
    max_side = 768

    print(f"Extracting head vectors n={len(items)} tasks={tasks}", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(DEFAULT_MODEL),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(DEFAULT_MODEL), trust_remote_code=False)
    model.eval()

    meta = []
    chunks = []
    t0 = time.time()
    for i, item in enumerate(items):
        for task in tasks:
            prompt = build_prompt(item, task)
            ref = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], item["pair_id"], "commonsense")
                ).convert("RGB"),
                max_side,
            )
            imgs = {
                "commonsense": resize_max(
                    Image.open(
                        image_path(images_root, item["subcategory"], item["pair_id"], "commonsense")
                    ).convert("RGB"),
                    max_side,
                ),
                "counterfactual": resize_max(
                    Image.open(
                        image_path(
                            images_root, item["subcategory"], item["pair_id"], "counterfactual"
                        )
                    ).convert("RGB"),
                    max_side,
                ),
                "gauss480": pure_gauss_image(ref.size, sigma=sigma, seed=stable_seed(item["pair_id"])),
            }
            vecs = []
            for sname in SETTING_NAMES:
                img = None if sname == "no_img" else imgs[sname]
                vecs.append(extract_head_outputs_last(model, processor, img, prompt))
            chunks.append(np.stack(vecs, axis=0))  # [4, L, H, D]
            meta.append({"pair_id": item["pair_id"], "task": task})
            print(f"  [{len(meta)}] {item['pair_id']} {task}", flush=True)

    arr = np.stack(chunks, axis=0).astype(np.float16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        vectors=arr,
        meta=json.dumps(meta),
        settings=json.dumps(list(SETTING_NAMES)),
    )
    print(f"Saved {out_path} shape={arr.shape} in {time.time()-t0:.0f}s", flush=True)
    return out_path


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attn_jsonl", type=Path, default=ATTN_DEFAULT)
    p.add_argument("--sim_jsonl", type=Path, default=SIM_DEFAULT)
    p.add_argument("--vectors_npz", type=Path, default=VECTORS_DEFAULT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--pair_limit", type=int, default=50)
    p.add_argument("--img_detach_pct", type=float, default=25.0)
    p.add_argument("--top_k", type=int, default=30)
    p.add_argument("--min_layer", type=int, default=10)
    p.add_argument("--min_mean_norm", type=float, default=0.01,
                   help="Drop near-zero head outputs (degenerate early layers)")
    p.add_argument("--geometry_panel", action="store_true",
                   help="Write geometry_panel.json comparing cohesion metrics")
    p.add_argument("--cohesion_method", default="l2_inv",
                   choices=("dir_R", "l2_inv", "l2_inv_unit", "norm_cv", "abs_dir_R"),
                   help="Cohesion metric for main ranking axes")
    p.add_argument("--extract_vectors", action="store_true")
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.extract_vectors:
        extract_vectors_npz(args.vectors_npz, args.pair_limit, args.device)

    attn = load_attn_by_pair_task(args.attn_jsonl, args.pair_limit)
    records = [json.loads(l) for l in args.sim_jsonl.read_text().splitlines() if l.strip()]
    if args.pair_limit:
        allowed = {pid for pid, _ in attn.keys()}
        records = [r for r in records if r["pair_id"] in allowed]

    nL, nH = records[0]["n_layers"], records[0]["n_heads"]
    cs_img, g_img, pooled_img = aggregate_image_mass(attn)

    pct = np.percentile(pooled_img.reshape(-1), args.img_detach_pct)
    img_detach_mask = pooled_img <= pct

    used_vectors = False
    if args.vectors_npz.is_file():
        data = np.load(args.vectors_npz, allow_pickle=False)
        vectors = data["vectors"].astype(np.float32)
        cross_set, cross_task, mean_norm = cross_axes_from_vectors(
            vectors, method=args.cohesion_method
        )
        used_vectors = True
        if args.geometry_panel:
            panel = geometry_panel(
                vectors, pooled_img, img_detach_mask,
                min_layer=args.min_layer, min_mean_norm=args.min_mean_norm,
            )
            panel_path = args.out_dir / "geometry_panel.json"
            panel_path.write_text(json.dumps(panel, indent=2))
            print(f"Wrote {panel_path}")
            print("\n=== Watch heads by metric (setting / task) ===")
            for row in panel["watch_heads"]:
                print(f"  {row['head']}")
                for m in panel["methods"]:
                    print(f"    {m:12s}  set={row[f'{m}_setting']:.3f}  task={row[f'{m}_task']:.3f}")
    else:
        cross_set = cross_setting_from_cosines(records)
        cross_task = None
        mean_norm = np.ones((nL, nH))

    active_mask = img_detach_mask & (mean_norm >= args.min_mean_norm)

    z_set = zscore(cross_set)
    z_img = zscore(-pooled_img)

    if cross_task is not None:
        z_task = zscore(cross_task)
        linguistic_score = z_img + z_set + z_task
        prior_stable_score = z_img + z_set - z_task
        prior_elusive_score = z_img - z_set - z_task
        prior_score = prior_stable_score
    else:
        linguistic_score = z_img + z_set
        prior_score = z_img + z_set
        print(
            "WARNING: no vectors_npz — cross_task unavailable. "
            "Run with --extract_vectors for prior vs linguistic split.",
            flush=True,
        )

    ling_rank = rank_heads(linguistic_score, mask=active_mask, top_k=args.top_k, min_layer=args.min_layer)
    prior_rank = rank_heads(prior_score, mask=active_mask, top_k=args.top_k, min_layer=args.min_layer)
    elusive_rank = (
        rank_heads(prior_elusive_score, mask=active_mask, top_k=args.top_k, min_layer=args.min_layer)
        if cross_task is not None else []
    )

    def head_detail(L: int, h: int) -> dict:
        d = {
            "head": head_key(L, h),
            "img_pooled": float(pooled_img[L, h]),
            "cross_setting": float(cross_set[L, h]),
            "mean_output_norm": float(mean_norm[L, h]),
            "img_detached": bool(img_detach_mask[L, h]),
        }
        if cross_task is not None:
            d["cross_task"] = float(cross_task[L, h])
            d["linguistic_score"] = float(linguistic_score[L, h])
            d["prior_score"] = float(prior_score[L, h])
        return d

    detail_heads = set()
    for row in ling_rank[:15] + prior_rank[:15]:
        detail_heads.add((row["layer"], row["head_idx"]))

    summary = {
        "used_vectors": used_vectors,
        "vectors_npz": str(args.vectors_npz) if used_vectors else None,
        "n_instances": len(records),
        "img_detach_pct": args.img_detach_pct,
        "n_img_detached_heads": int(img_detach_mask.sum()),
        "n_active_stage2_heads": int(active_mask.sum()),
        "stage2_linguistic_top": ling_rank,
        "stage2_prior_stable_top": prior_rank,
        "stage2_prior_elusive_top": elusive_rank,
        "head_details": [head_detail(L, h) for L, h in sorted(detail_heads)],
        "methodology": {
            "quadrants": {
                "linguistic": "high setting, high task",
                "prior_stable": "high setting, low task",
                "vision_generic": "low setting, high task",
                "prior_elusive": "low setting, low task (hard prior — varies everywhere)",
            },
            "cohesion_method": args.cohesion_method if used_vectors else "cosine_proxy",
            "cross_setting": "mean_q cohesion({v_q,s for 4 settings})",
            "cross_task": "cohesion({mean_s v_q,s for each question q})",
            "recommended_metric": "l2_inv — captures direction AND magnitude spread to centroid",
        },
    }

    out_path = args.out_dir / "prior_linguistic_rank.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")

    def fmt_row(r, d):
        base = f"  {r['head']:8s}  set={d['cross_setting']:.3f}  img={d['img_pooled']:.4f}"
        if cross_task is not None:
            return base + f"  task={d['cross_task']:.3f}  score={r['score']:+.2f}"
        return base + f"  score={r['score']:+.2f}"

    print("\n=== Linguistic (high cross_setting + high cross_task) ===")
    for r in ling_rank[:15]:
        print(fmt_row(r, head_detail(r["layer"], r["head_idx"])))
    print("\n=== Prior-stable (high setting + low task) ===")
    for r in prior_rank[:15]:
        print(fmt_row(r, head_detail(r["layer"], r["head_idx"])))
    if elusive_rank:
        print("\n=== Prior-elusive (low setting + low task) ===")
        for r in elusive_rank[:15]:
            print(fmt_row(r, head_detail(r["layer"], r["head_idx"])))


if __name__ == "__main__":
    main()
