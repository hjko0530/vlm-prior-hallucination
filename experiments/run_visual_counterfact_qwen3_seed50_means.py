#!/usr/bin/env python3
"""Fair test: at failing σ_n, is mean_10(hσ^k−hG) a purer v_σn than single seeds?

Notation:
  X_k = h_{σ_n}^{(k)} − h_G = v_{σ_n} + δ^{(k)}
  μ_g = mean of 10 seeds in group g  (5 disjoint groups from K=50)

Cannot compare PCA rank of 50 pts vs 5 pts (rank ≤ n−1). Fair checks:
  (1) pairwise cos(50 singles) vs pairwise cos(5 means)
  (2) uncentered PC1 energy of 5 means vs PC1 of random 5 singles (same n)
  (3) rel scatter rms||·−centroid|| / ||centroid||
  (4) cos to h0−hG and to milder (h_160−hG)  [recoverable-overlap check]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_visual_counterfact_qwen3_seedK_mean import (
    G_SIGMA,
    LAYERS,
    MAX_SIDE,
    PARQUET,
    QWEN3,
    add_noise,
    decode_image,
    last_token_hs,
    load_rows,
    make_prompt,
    parse_color,
    pure_gauss,
    resize_max,
    score_cf,
    stable_seed,
    vec,
    cos,
)
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
OUT = HERE / "unclear_experiments_qwen3" / "visual_counterfact_seed50_means"

# 5 CF pairs that failed all seeds at σ480 in the K=8 run
IDS = [24, 128, 163, 165, 168]
SIGMA_N = 480
SIGMA_MILD = 160  # i < n, for α v_σn + ε(i)
K = 50
GSIZE = 10
N_BOOT = 200


def pc1_uncentered(X: np.ndarray) -> float:
    """Fraction of ||X||_F^2 in the first right singular vector (shared direction)."""
    # X: n × d
    Xc = X.astype(np.float64, copy=False)
    # n << d
    G = Xc @ Xc.T
    evals = np.clip(np.linalg.eigvalsh(G)[::-1], 0, None)
    return float(evals[0] / (evals.sum() + 1e-12))


def pairwise_cos(X: np.ndarray) -> float:
    n = len(X)
    cs = []
    for i in range(n):
        for j in range(i + 1, n):
            cs.append(cos(X[i], X[j]))
    return float(np.mean(cs)) if cs else 1.0


def rel_scatter(X: np.ndarray) -> float:
    mu = X.mean(0)
    rms = float(np.sqrt(np.mean(np.sum((X - mu) ** 2, 1))))
    return float(rms / (np.linalg.norm(mu) + 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_rows(IDS)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "1"))
    print("ids", IDS, "σ_n", SIGMA_N, "K", K, "cuda", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN3), torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    processor = AutoProcessor.from_pretrained(str(QWEN3))
    model.eval()

    all_rows = []
    dump = {}
    for rec in pairs:
        rid, obj, wk, cf = rec["row_idx"], rec["object"], rec["wk"], rec["cf"]
        prompt = make_prompt(obj)
        im0 = rec["im_cf"]
        print(f"\n=== {rid} {obj} wk={wk} cf={cf} ===", flush=True)
        h0 = last_token_hs(model, processor, im0, prompt)
        sc0 = score_cf(model, processor, im0, prompt, wk, cf)
        imG = pure_gauss(im0.size, G_SIGMA, stable_seed("gauss", rid, G_SIGMA))
        hG = last_token_hs(model, processor, imG, prompt)
        im_m = add_noise(im0, SIGMA_MILD, stable_seed("pix", rid, SIGMA_MILD, 0))
        hM = last_token_hs(model, processor, im_m, prompt)
        scM = score_cf(model, processor, im_m, prompt, wk, cf)

        Xs = {L: [] for L in LAYERS}
        n_ok = 0
        for k in range(K):
            im = add_noise(im0, SIGMA_N, stable_seed("pix50", rid, SIGMA_N, k))
            hk = last_token_hs(model, processor, im, prompt)
            if k < 5 or k % 10 == 0:
                sc = score_cf(model, processor, im, prompt, wk, cf)
                n_ok += int(sc["cf_ok"])
                print(f"  k={k:02d} cf_ok={sc['cf_ok']} m={sc['margin']:.2f}", flush=True)
            for L in LAYERS:
                Xs[L].append(vec(hk, L) - vec(hG, L))
        print(f"  clear_ok={sc0['cf_ok']} mild{SIGMA_MILD}_ok={scM['cf_ok']}  scored_ok≈{n_ok}/~8", flush=True)

        dump[rid] = {"object": obj}
        prow = {"row_idx": rid, "object": obj, "wk": wk, "cf": cf, "sigma_n": SIGMA_N, "layers": {}}
        rng = np.random.default_rng(0)
        for L in LAYERS:
            X = np.stack(Xs[L])  # 50 × d
            groups = [X[g * GSIZE : (g + 1) * GSIZE].mean(0) for g in range(K // GSIZE)]
            M = np.stack(groups)  # 5 × d
            v0 = vec(h0, L) - vec(hG, L)
            vm = vec(hM, L) - vec(hG, L)
            # bootstrap 5 random singles
            boot = []
            for _ in range(N_BOOT):
                idx = rng.choice(K, size=5, replace=False)
                boot.append(pc1_uncentered(X[idx]))
            prow["layers"][str(L)] = {
                "pc1_50singles": pc1_uncentered(X),
                "pc1_5means": pc1_uncentered(M),
                "pc1_5singles_boot_mean": float(np.mean(boot)),
                "pc1_5singles_boot_std": float(np.std(boot)),
                "paircos_50": pairwise_cos(X),
                "paircos_5means": pairwise_cos(M),
                "relsc_50": rel_scatter(X),
                "relsc_5means": rel_scatter(M),
                "cos_single_v0": float(np.mean([cos(X[k], v0) for k in range(K)])),
                "cos_meanAll_v0": float(cos(X.mean(0), v0)),
                "cos_5means_v0": float(np.mean([cos(M[g], v0) for g in range(len(M))])),
                "cos_single_mild": float(np.mean([cos(X[k], vm) for k in range(K)])),
                "cos_meanAll_mild": float(cos(X.mean(0), vm)),
                "cos_5means_mild": float(np.mean([cos(M[g], vm) for g in range(len(M))])),
            }
        all_rows.append(prow)

    (OUT / "metrics.json").write_text(json.dumps(all_rows, indent=2))

    lines = [
        f"# 50 seeds @ σ={SIGMA_N} (CF-fail pairs) · 5 means of 10 vs singles\n",
        "Uncentered PC1 = shared-direction energy. Fair same-n: 5 means vs random 5 singles.\n",
        "If mean purifies v_σn: paircos↑, rel scatter↓, PC1(5 means) > PC1(5 singles), cos to mild/h0 ↑ slightly.\n",
    ]
    for L in LAYERS:
        lines.append(f"\n## L{L}  mean over 5 pairs\n")
        lines.append(
            "| metric | 50 singles | 5 means (of 10) | 5 random singles |"
        )
        lines.append("| --- | --- | --- | --- |")

        def avg(key):
            return float(np.mean([r["layers"][str(L)][key] for r in all_rows]))

        lines.append(
            f"| uncentered PC1 | {avg('pc1_50singles'):.4f} | **{avg('pc1_5means'):.4f}** | {avg('pc1_5singles_boot_mean'):.4f}±{avg('pc1_5singles_boot_std'):.4f} |"
        )
        lines.append(f"| pairwise cos | {avg('paircos_50'):.4f} | **{avg('paircos_5means'):.4f}** | — |")
        lines.append(f"| rel scatter | {avg('relsc_50'):.4f} | **{avg('relsc_5means'):.4f}** | — |")
        lines.append(f"| cos to h0−hG | {avg('cos_single_v0'):.4f} | {avg('cos_5means_v0'):.4f} (all50 μ {avg('cos_meanAll_v0'):.4f}) | — |")
        lines.append(
            f"| cos to σ{SIGMA_MILD}−hG | {avg('cos_single_mild'):.4f} | {avg('cos_5means_mild'):.4f} (all50 μ {avg('cos_meanAll_mild'):.4f}) | — |"
        )
        lines.append("\nPer pair PC1 (5 means vs 5-single boot):\n")
        for r in all_rows:
            d = r["layers"][str(L)]
            lines.append(
                f"- {r['row_idx']} {r['object']}: means {d['pc1_5means']:.4f} vs singles {d['pc1_5singles_boot_mean']:.4f}±{d['pc1_5singles_boot_std']:.4f}"
            )
    (OUT / "seed50_means.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
