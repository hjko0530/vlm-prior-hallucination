#!/usr/bin/env python3
"""Are (h−hG) planes the same across pixel-Gauss / blur / shrink+pad?

Per CF image: PCA of {h_level − hG} within each noise family → U_pix, U_blur, U_pad.
Overlap = ||Ua^T Ub||_F^2 / k  (1 = same k-plane). Also pooled across 10 pairs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
HS_DIR = HERE / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne_L15_L20_gauss480" / "hs_pairs"
EXTRA = HERE / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne5_blur_pad_hs"
OUT = EXTRA / "noise_planes"
SET_DIRS = [
    HERE / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne5_pairs",
    HERE / "unclear_experiments_qwen3" / "visual_counterfact_color_tsne5_pairs_b",
]
LAYERS = [20, 27, 31]
PIX = [40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600]
BLUR = [2, 4, 8, 12, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60]
PAD = [2, 3, 4, 6, 8, 12, 16, 24, 32, 36]
KS = (1, 2, 3)


def vec(h, L):
    a = h[L].float().numpy() if torch.is_tensor(h) else np.asarray(h[L], np.float32)
    return np.ascontiguousarray(np.squeeze(a).astype(np.float64))


def load_h(pix_obj, extra, role: str, kind: str, level: int, L: int):
    key = "h_wk" if role == "wk" else "h_cf"
    if kind == "gauss":
        return vec(pix_obj["h_gauss"], L)
    if kind == "pix":
        if str(level) in pix_obj.get("by_sigma", {}):
            return vec(pix_obj["by_sigma"][str(level)][key], L)
        return vec(extra["by_pix"][str(level)][key], L)
    if kind == "blur":
        return vec(extra["by_blur"][str(level)][key], L)
    if kind == "pad":
        return vec(extra["by_pad"][str(level)][key], L)
    raise KeyError((kind, level))


def recs():
    seen = {}
    for d in SET_DIRS:
        for r in json.loads((d / "src_pairs.json").read_text())["pairs"]:
            seen[int(r["row_idx"])] = r
    return list(seen.values())


def pca_U(cols, k):
    X = np.stack(cols, 1)  # d × n
    X = X - X.mean(1, keepdims=True)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    k = min(k, U.shape[1], X.shape[1])
    tot = float(np.sum(S**2) + 1e-12)
    cum = np.cumsum(S**2) / tot
    return U[:, :k], S[:k], cum


def overlap(Ua, Ub, k):
    A, B = Ua[:, :k], Ub[:, :k]
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(np.sum(s**2) / k), [float(x) for x in s]


def energy_in_plane(cols, U, k):
    Uk = U[:, :k]
    fr = []
    for v in cols:
        n2 = float(v @ v) + 1e-12
        fr.append(float(np.sum((Uk.T @ v) ** 2) / n2))
    return float(np.mean(fr))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = recs()
    families = {"pix": PIX, "blur": BLUR, "pad": PAD}
    per = []  # per pair / role / layer
    pooled = {L: {fam: [] for fam in families} for L in LAYERS}

    for rec in pairs:
        rid = int(rec["row_idx"])
        pix_obj = torch.load(HS_DIR / rec["file"], map_location="cpu", weights_only=False)
        extra = torch.load(EXTRA / f"color__{rid:05d}.pt", map_location="cpu", weights_only=False)
        for role in ("cf", "wk"):
            for L in LAYERS:
                hG = load_h(pix_obj, extra, role, "gauss", 480, L)
                cols = {}
                for fam, levels in families.items():
                    cs = []
                    for lv in levels:
                        try:
                            cs.append(load_h(pix_obj, extra, role, fam, lv, L) - hG)
                        except KeyError:
                            continue
                    cols[fam] = cs
                    pooled[L][fam].extend(cs)
                Us, cums = {}, {}
                for fam in families:
                    U, S, cum = pca_U(cols[fam], max(KS))
                    Us[fam], cums[fam] = U, cum
                row = {
                    "row_idx": rid,
                    "object": rec["object"],
                    "role": role,
                    "layer": L,
                    "var": {fam: [float(cums[fam][k - 1]) for k in KS] for fam in families},
                    "overlap": {},
                    "xfer_energy": {},
                }
                for a, b in (("pix", "blur"), ("pix", "pad"), ("blur", "pad")):
                    row["overlap"][f"{a}-{b}"] = {str(k): overlap(Us[a], Us[b], k)[0] for k in KS}
                for src, tgt in (("pix", "blur"), ("pix", "pad"), ("blur", "pix"), ("pad", "pix"), ("blur", "pad"), ("pad", "blur")):
                    row["xfer_energy"][f"{src}->{tgt}"] = {
                        str(k): energy_in_plane(cols[tgt], Us[src], k) for k in KS
                    }
                per.append(row)

    (OUT / "per_pair.json").write_text(json.dumps(per, indent=2))

    # pooled planes
    pooled_ov = {}
    pooled_var = {}
    Us_pool = {L: {} for L in LAYERS}
    for L in LAYERS:
        pooled_var[L] = {}
        for fam in families:
            U, S, cum = pca_U(pooled[L][fam], 16)
            Us_pool[L][fam] = U
            pooled_var[L][fam] = [float(cum[k - 1]) for k in (1, 2, 3, 8, 16)]
        pooled_ov[L] = {}
        for a, b in (("pix", "blur"), ("pix", "pad"), ("blur", "pad")):
            pooled_ov[L][f"{a}-{b}"] = {str(k): overlap(Us_pool[L][a], Us_pool[L][b], k)[0] for k in (1, 2, 3, 8)}

    def mean_cf(L, path_keys):
        xs = []
        for r in per:
            if r["role"] != "cf" or r["layer"] != L:
                continue
            d = r
            for k in path_keys:
                d = d[k]
            xs.append(d)
        return float(np.mean(xs))

    lines = [
        "# Shared (h−hG) planes: pix Gauss vs blur vs shrink+pad\n",
        "10 color pairs · CF. Overlap \(=\\|U_a^\\top U_b\\|_F^2/k\) (1 = same k-plane).\n",
        "xfer = mean energy of family-B vectors inside family-A’s k-plane (fit on that image).\n",
        "Pooled = one PCA on all 10 pairs’ differences stacked.\n",
    ]
    for L in LAYERS:
        lines.append(f"\n## L{L}  per-image CF mean (n=10)\n")
        lines.append("| k | var pix | var blur | var pad | ov pix–blur | ov pix–pad | ov blur–pad | pix→blur | pix→pad | blur→pix |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for k in KS:
            vp = mean_cf(L, ["var", "pix"]) if False else None
            def v(fam):
                return mean_cf(L, ["var", fam]) if False else float(
                    np.mean([r["var"][fam][k - 1] for r in per if r["role"] == "cf" and r["layer"] == L])
                )
            def ov(ab):
                return float(
                    np.mean([r["overlap"][ab][str(k)] for r in per if r["role"] == "cf" and r["layer"] == L])
                )
            def xf(s):
                return float(
                    np.mean([r["xfer_energy"][s][str(k)] for r in per if r["role"] == "cf" and r["layer"] == L])
                )
            lines.append(
                f"| {k} | {v('pix'):.2f} | {v('blur'):.2f} | {v('pad'):.2f} | "
                f"{ov('pix-blur'):.2f} | {ov('pix-pad'):.2f} | {ov('blur-pad'):.2f} | "
                f"{xf('pix->blur'):.2f} | {xf('pix->pad'):.2f} | {xf('blur->pix'):.2f} |"
            )
        lines.append(f"\n### L{L} pooled (all pairs × levels)\n")
        lines.append(
            f"var top-1/2/3: pix {pooled_var[L]['pix'][:3]} blur {pooled_var[L]['blur'][:3]} pad {pooled_var[L]['pad'][:3]}\n"
        )
        lines.append(
            f"overlap k=1,2,3,8: pix–blur { [round(pooled_ov[L]['pix-blur'][str(k)],3) for k in (1,2,3,8)] } "
            f"pix–pad { [round(pooled_ov[L]['pix-pad'][str(k)],3) for k in (1,2,3,8)] } "
            f"blur–pad { [round(pooled_ov[L]['blur-pad'][str(k)],3) for k in (1,2,3,8)] }\n"
        )

    (OUT / "noise_planes.md").write_text("\n".join(lines) + "\n")

    # figure: per-image overlap k=2
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True)
    pairs_ov = [("pix-blur", "pix vs blur"), ("pix-pad", "pix vs pad"), ("blur-pad", "blur vs pad")]
    for ax, L in zip(axes, LAYERS):
        xs = np.arange(3)
        for k, mk, lab in ((1, "o", "k=1 dir"), (2, "s", "k=2 plane")):
            ys = []
            for key, _ in pairs_ov:
                ys.append(
                    np.mean([r["overlap"][key][str(k)] for r in per if r["role"] == "cf" and r["layer"] == L])
                )
            ax.plot(xs, ys, marker=mk, label=lab)
        ax.set_xticks(xs)
        ax.set_xticklabels([p[1] for p in pairs_ov], rotation=15)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="#aaa", lw=0.7, ls="--")
        ax.set_title(f"L{L}")
        ax.set_ylabel("mean overlap")
        if L == 31:
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Per-image CF · do pix / blur / pad (h−hG) share a plane?  (1 = identical)", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "plane_overlap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("ALL DONE", OUT, flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
