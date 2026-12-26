#!/usr/bin/env python3
"""Fit linear M for v = M(hσ−hG). Filter (safe) vs predictor (can hallucinate)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HS = Path(__file__).resolve().parent / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne_L15_L20_gauss480" / "hs_pairs"
OUT = Path(__file__).resolve().parent / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne5_blur_pad_hs" / "collinearity"
LAYERS = [27, 31]
SIG = [80, 160, 240, 320]


def vec(h, L):
    return np.ascontiguousarray(np.squeeze(h[L].float().numpy()).astype(np.float64))


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pca_U(cols, k):
    X = np.stack(cols, 1)
    X = X - X.mean(1, keepdims=True)
    U, _, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, : min(k, U.shape[1])]


def main():
    recs = []
    for fp in sorted(HS.glob("color__*.pt")):
        o = torch.load(fp, map_location="cpu", weights_only=False)
        recs.append(o)
    n = len(recs)
    mid = n // 2
    print("n", n, flush=True)
    lines = [
        "# Linear M on (hσ−hG): filter vs predictor (even train / odd test, CF)\n",
        "Filter keeps a subspace of *this* difference. Predictor Y≈(hσ−hG)B can add energy not in hσ.\n",
        "cos_task = cos(v, h0_CF−h0_WK). cos_vis = cos(v, h0_CF−hG).\n",
    ]

    for L in LAYERS:
        lines.append(f"\n## L{L}\n")
        lines.append("| σ | M | cos_task | cos_vis | ‖v‖/‖d‖ |")
        lines.append("| --- | --- | --- | --- | --- |")
        for s in SIG:
            train, test = recs[:mid], recs[mid:]

            def pack(split, role_key):
                d, task, vis = [], [], []
                for o in split:
                    hG = vec(o["h_gauss"], L)
                    h0c = vec(o["by_sigma"]["0"]["h_cf"], L)
                    h0w = vec(o["by_sigma"]["0"]["h_wk"], L)
                    hs = vec(o["by_sigma"][str(s)][role_key], L)
                    d.append(hs - hG)
                    task.append(h0c - h0w)
                    vis.append(h0c - hG)
                return np.stack(d), np.stack(task), np.stack(vis)

            Xtr, Ttr, Vtr = pack(train, "h_cf")
            Xte, Tte, Vte = pack(test, "h_cf")
            # also train vis diffs from WK for a richer vis PCA
            Xtr_w, _, Vtr_w = pack(train, "h_wk")

            U_task8 = pca_U(list(Ttr), 8)
            U_task32 = pca_U(list(Ttr), 32)
            U_vis16 = pca_U(list(Vtr) + list(Vtr_w), 16)

            # Wiener gains on task-8: g_j = cov(t_j, x_j) / var(x_j)
            Zx = Xtr @ U_task8
            Zt = Ttr @ U_task8
            g = np.sum(Zx * Zt, 0) / (np.sum(Zx * Zx, 0) + 1e-12)
            g = np.clip(g, 0.0, 2.0)

            # rank-8 RRR predictor: PCA(X) → linear map to T  (then we use predicted task vec as v)
            Ux = pca_U(list(Xtr), 8)
            Z = Xtr @ Ux
            # T ≈ Z W  => W = pinv(Z) T
            W = np.linalg.pinv(Z) @ Ttr  # 8 × d

            # ridge shrink identity toward task: M = (1-β)I + β P  not used

            def apply_all(x):
                return {
                    "I (sub)": x,
                    "P_task8": U_task8 @ (U_task8.T @ x),
                    "P_task32": U_task32 @ (U_task32.T @ x),
                    "Wiener_task8": U_task8 @ (g * (U_task8.T @ x)),
                    "P_vis16": U_vis16 @ (U_vis16.T @ x),
                    "RRR8→task": (x @ Ux) @ W,  # predictor
                }

            acc = defaultdict(list)
            for x, t, vis in zip(Xte, Tte, Vte):
                nd = np.linalg.norm(x) + 1e-12
                for name, v in apply_all(x).items():
                    acc[name].append(
                        (cos(v, t), cos(v, vis), float(np.linalg.norm(v) / nd))
                    )
            for name in ("I (sub)", "P_task8", "P_task32", "Wiener_task8", "P_vis16", "RRR8→task"):
                a = np.array(acc[name])
                lines.append(
                    f"| {s} | {name} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.3f} |"
                )
            lines.append("| | | | | |")
    text = "\n".join(lines) + "\n"
    (OUT / "fit_M.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
