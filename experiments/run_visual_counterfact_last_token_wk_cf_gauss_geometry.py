#!/usr/bin/env python3
"""Last-token HS geometry: WK vs CF vs pureGauss480, every decoder layer.

Reuses saved Visual-Counterfact color triples (sigma=0) and matching
h_pure_gauss480.pt. No t-SNE.

Tests
  1. Paired native-space distances + Wilcoxon
  2. Pair-grouped linear probes (10-fold) + LOPO nearest-centroid
  3. Shared Δ=h_CF−h_WK alignment vs CF-shuffle null
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
HS_DIR = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_map_steer"
    / "hs_triples_noise"
)
GAUSS_PATH = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_color_tsne_L15_L20_gauss480"
    / "h_pure_gauss480.pt"
)
OUT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_last_token_wk_cf_gauss_geometry"
)
N_LAYERS = 28
N_PERM = 200
N_SPLITS = 10
RNG = np.random.default_rng(0)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def pairwise_cos_mean(D: np.ndarray) -> float:
    """Mean cosine among rows of D, excluding diagonal."""
    n = D.shape[0]
    if n < 2:
        return float("nan")
    X = D.astype(np.float64, copy=False)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    nrm = np.maximum(nrm, 1e-12)
    Xn = X / nrm
    G = Xn @ Xn.T
    return float((G.sum() - np.trace(G)) / (n * (n - 1)))


def load_bank():
    gauss = torch.load(GAUSS_PATH, map_location="cpu", weights_only=False)
    g_by = gauss["by_row"]
    rows = []
    for fp in sorted(HS_DIR.glob("color__*.pt")):
        d = torch.load(fp, map_location="cpu", weights_only=False)
        rid = int(d["row_idx"])
        h_wk = d["by_sigma"]["0"]["h_wk"].float().numpy()
        h_cf = d["by_sigma"]["0"]["h_cf"].float().numpy()
        h_g = g_by[rid].float().numpy()
        rows.append(
            {
                "row_idx": rid,
                "role": d["role"],
                "h_wk": h_wk,
                "h_cf": h_cf,
                "h_g": h_g,
            }
        )
    return rows


def stack_layer(rows, L: int):
    wk = np.stack([r["h_wk"][L] for r in rows], 0)
    cf = np.stack([r["h_cf"][L] for r in rows], 0)
    g = np.stack([r["h_g"][L] for r in rows], 0)
    return wk, cf, g


def mean_ci(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    m = float(np.nanmean(x))
    se = float(np.nanstd(x, ddof=1) / np.sqrt(max(len(x), 1)))
    return m, 1.96 * se


def wilcoxon_less(a, b):
    try:
        res = stats.wilcoxon(a, b, alternative="less", zero_method="wilcox")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def test1_distances(wk, cf, g):
    d_wc = np.linalg.norm(wk - cf, axis=1)
    d_wg = np.linalg.norm(wk - g, axis=1)
    d_cg = np.linalg.norm(cf - g, axis=1)
    c_wc = np.array([cos(a, b) for a, b in zip(wk, cf)])
    c_wg = np.array([cos(a, b) for a, b in zip(wk, g)])
    c_cg = np.array([cos(a, b) for a, b in zip(cf, g)])
    ratio = d_wc / np.maximum(0.5 * (d_wg + d_cg), 1e-12)
    w_stat, w_p = wilcoxon_less(d_wc, d_wg)
    return {
        "n": int(len(d_wc)),
        "l2_wk_cf": {"mean": mean_ci(d_wc)[0], "ci95": mean_ci(d_wc)[1]},
        "l2_wk_g": {"mean": mean_ci(d_wg)[0], "ci95": mean_ci(d_wg)[1]},
        "l2_cf_g": {"mean": mean_ci(d_cg)[0], "ci95": mean_ci(d_cg)[1]},
        "cos_wk_cf": {"mean": mean_ci(c_wc)[0], "ci95": mean_ci(c_wc)[1]},
        "cos_wk_g": {"mean": mean_ci(c_wg)[0], "ci95": mean_ci(c_wg)[1]},
        "cos_cf_g": {"mean": mean_ci(c_cg)[0], "ci95": mean_ci(c_cg)[1]},
        "ratio_wc_over_to_g": {"mean": mean_ci(ratio)[0], "ci95": mean_ci(ratio)[1]},
        "wilcoxon_dWC_lt_dWG": {"stat": w_stat, "p": w_p},
        "frac_dWC_lt_dWG": float(np.mean(d_wc < d_wg)),
        "norm_wk": {"mean": mean_ci(np.linalg.norm(wk, axis=1))[0]},
        "norm_cf": {"mean": mean_ci(np.linalg.norm(cf, axis=1))[0]},
        "norm_g": {"mean": mean_ci(np.linalg.norm(g, axis=1))[0]},
        "_d_wc": d_wc,
        "_d_wg": d_wg,
        "_d_cg": d_cg,
        "_ratio": ratio,
    }


def nearest_centroid_lopo(wk, cf, g):
    """Leave-one-pair-out nearest class-mean (cosine)."""
    n = len(wk)
    tasks = {
        "3way": (
            np.concatenate([wk, cf, g], 0),
            np.array([0] * n + [1] * n + [2] * n),
            np.concatenate([np.arange(n)] * 3),
        ),
        "vis_vs_gauss": (
            np.concatenate([wk, cf, g], 0),
            np.array([0] * (2 * n) + [1] * n),
            np.concatenate([np.arange(n), np.arange(n), np.arange(n)]),
        ),
        "cf_vs_wk": (
            np.concatenate([wk, cf], 0),
            np.array([0] * n + [1] * n),
            np.concatenate([np.arange(n), np.arange(n)]),
        ),
    }
    out = {}
    for name, (X, y, grp) in tasks.items():
        pred = np.empty(len(y), dtype=int)
        classes = np.unique(y)
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        for i in range(n):
            tr = grp != i
            te = grp == i
            means = []
            for c in classes:
                m = Xn[tr & (y == c)].mean(0)
                m = m / max(float(np.linalg.norm(m)), 1e-12)
                means.append(m)
            M = np.stack(means, 0)
            pred[te] = classes[np.argmax(Xn[te] @ M.T, axis=1)]
        out[name] = float(np.mean(pred == y))
    return out


def grouped_linear_probe(wk, cf, g):
    n = len(wk)
    tasks = {
        "3way": (
            np.concatenate([wk, cf, g], 0),
            np.array([0] * n + [1] * n + [2] * n),
            np.concatenate([np.arange(n)] * 3),
            1.0 / 3.0,
        ),
        "vis_vs_gauss": (
            np.concatenate([wk, cf, g], 0),
            np.array([0] * (2 * n) + [1] * n),
            np.concatenate([np.arange(n)] * 3),
            2.0 / 3.0,  # majority class is vis; report balanced below
        ),
        "cf_vs_wk": (
            np.concatenate([wk, cf], 0),
            np.array([0] * n + [1] * n),
            np.concatenate([np.arange(n), np.arange(n)]),
            0.5,
        ),
    }
    # vis_vs_gauss chance if always predicting vis is 2/3; also compute balanced acc
    out = {}
    for name, (X, y, grp, chance) in tasks.items():
        clf = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            RidgeClassifier(alpha=1.0),
        )
        gkf = GroupKFold(n_splits=min(N_SPLITS, n))
        preds = np.empty(len(y), dtype=int)
        for tr, te in gkf.split(X, y, grp):
            clf.fit(X[tr], y[tr])
            preds[te] = clf.predict(X[te])
        acc = float(np.mean(preds == y))
        # balanced
        bals = []
        for c in np.unique(y):
            m = y == c
            bals.append(float(np.mean(preds[m] == y[m])))
        out[name] = {
            "acc": acc,
            "balanced_acc": float(np.mean(bals)),
            "chance": float(chance),
        }
    return out


def test3_delta(wk, cf, g):
    n = len(wk)
    delta = cf - wk
    obs = pairwise_cos_mean(delta)
    # LOPO cosine of Δ_i to mean Δ_{-i}
    lopo = []
    for i in range(n):
        mu = delta[np.arange(n) != i].mean(0)
        lopo.append(cos(delta[i], mu))
    lopo = np.asarray(lopo)
    # shuffle CF onto other WK
    nulls = []
    idx = np.arange(n)
    for _ in range(N_PERM):
        perm = RNG.permutation(idx)
        # avoid identity-heavy perms: fine, expected overlap 1
        dnull = cf[perm] - wk
        nulls.append(pairwise_cos_mean(dnull))
    nulls = np.asarray(nulls)
    p = float(np.mean(nulls >= obs))
    # also: is Δ aligned with (mean vis − gauss)?
    vis_mu = 0.5 * (wk.mean(0) + cf.mean(0))
    g_mu = g.mean(0)
    obj_dir = vis_mu - g_mu
    align_obj = float(np.nanmean([cos(delta[i], obj_dir) for i in range(n)]))
    return {
        "mean_pairwise_cos_delta": obs,
        "null_mean": float(nulls.mean()),
        "null_p95": float(np.percentile(nulls, 95)),
        "perm_p_ge_obs": p,
        "lopo_cos_to_mean_delta": {
            "mean": mean_ci(lopo)[0],
            "ci95": mean_ci(lopo)[1],
        },
        "mean_cos_delta_to_vis_minus_gauss": align_obj,
        "_lopo": lopo,
        "_nulls": nulls,
    }


def plot_all(by_layer: list, path: Path):
    xs = [r["layer"] for r in by_layer]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), sharex=True)

    ax = axes[0, 0]
    for key, color, lab in [
        ("l2_wk_cf", "#1f77b4", "||WK−CF||"),
        ("l2_wk_g", "#d62728", "||WK−Gauss||"),
        ("l2_cf_g", "#ff7f0e", "||CF−Gauss||"),
    ]:
        m = np.array([r["dist"][key]["mean"] for r in by_layer])
        e = np.array([r["dist"][key]["ci95"] for r in by_layer])
        ax.plot(xs, m, color=color, lw=2, label=lab)
        ax.fill_between(xs, m - e, m + e, color=color, alpha=0.15)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_ylabel("L2")
    ax.set_title("Paired last-token distances")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    m = np.array([r["dist"]["ratio_wc_over_to_g"]["mean"] for r in by_layer])
    e = np.array([r["dist"]["ratio_wc_over_to_g"]["ci95"] for r in by_layer])
    ax.plot(xs, m, color="#1f77b4", lw=2)
    ax.fill_between(xs, m - e, m + e, color="#1f77b4", alpha=0.15)
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_ylabel("||WK−CF|| / mean(to Gauss)")
    ax.set_title("Are CF and WK closer to each other than to noise?")

    ax = axes[1, 0]
    ax.axhline(1 / 3, color="0.6", ls=":", lw=1.0, label="3-way chance")
    ax.axhline(0.5, color="0.8", ls=":", lw=1.0, label="binary chance")
    ax.plot(xs, [r["probe"]["3way"]["balanced_acc"] for r in by_layer], color="#9467bd", lw=2, label="3-way (bal.)")
    ax.plot(
        xs,
        [r["probe"]["vis_vs_gauss"]["balanced_acc"] for r in by_layer],
        color="#d62728",
        lw=2,
        label="(WK∪CF) vs Gauss",
    )
    ax.plot(
        xs,
        [r["probe"]["cf_vs_wk"]["balanced_acc"] for r in by_layer],
        color="#1f77b4",
        lw=2,
        label="CF vs WK",
    )
    ax.plot(xs, [r["centroid_lopo"]["cf_vs_wk"] for r in by_layer], color="#1f77b4", lw=1.2, ls="--", label="CF vs WK centroid")
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy")
    ax.set_title("Pair-grouped linear probe / LOPO centroid")
    ax.set_ylim(0.2, 1.02)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 1]
    obs = np.array([r["delta"]["mean_pairwise_cos_delta"] for r in by_layer])
    null_m = np.array([r["delta"]["null_mean"] for r in by_layer])
    null_p = np.array([r["delta"]["null_p95"] for r in by_layer])
    lopo = np.array([r["delta"]["lopo_cos_to_mean_delta"]["mean"] for r in by_layer])
    ax.plot(xs, obs, color="#1f77b4", lw=2, label="mean cos among Δ")
    ax.plot(xs, lopo, color="#2ca02c", lw=2, label="LOPO cos(Δ_i, mean Δ)")
    ax.plot(xs, null_m, color="0.45", lw=1.5, ls="--", label="CF-shuffle null mean")
    ax.fill_between(xs, null_m, null_p, color="0.45", alpha=0.15, label="null → 95%")
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine")
    ax.set_title("Is Δ = h_CF−h_WK a shared direction?")
    ax.legend(fontsize=7)

    fig.suptitle(
        "Visual-Counterfact color, last token  |  167 pairs  |  clear WK / CF vs pureGauss480",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slim_dist(d):
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def slim_delta(d):
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading HS...", flush=True)
    rows = load_bank()
    print(f"n_pairs={len(rows)} layers=1..{N_LAYERS}", flush=True)

    by_layer = []
    for L in range(1, N_LAYERS + 1):
        wk, cf, g = stack_layer(rows, L)
        dist = test1_distances(wk, cf, g)
        print(
            f"L{L:02d} dist  WC={dist['l2_wk_cf']['mean']:.2f}  "
            f"WG={dist['l2_wk_g']['mean']:.2f}  ratio={dist['ratio_wc_over_to_g']['mean']:.3f}  "
            f"p(WC<WG)={dist['wilcoxon_dWC_lt_dWG']['p']:.2e}",
            flush=True,
        )
        cent = nearest_centroid_lopo(wk, cf, g)
        print(
            f"     centroid LOPO  3way={cent['3way']:.3f}  vis/G={cent['vis_vs_gauss']:.3f}  "
            f"CF/WK={cent['cf_vs_wk']:.3f}",
            flush=True,
        )
        probe = grouped_linear_probe(wk, cf, g)
        print(
            f"     probe10  3way={probe['3way']['balanced_acc']:.3f}  "
            f"vis/G={probe['vis_vs_gauss']['balanced_acc']:.3f}  "
            f"CF/WK={probe['cf_vs_wk']['balanced_acc']:.3f}",
            flush=True,
        )
        delta = test3_delta(wk, cf, g)
        print(
            f"     Δ cos={delta['mean_pairwise_cos_delta']:.3f}  "
            f"null={delta['null_mean']:.3f}  p={delta['perm_p_ge_obs']:.3f}  "
            f"LOPO={delta['lopo_cos_to_mean_delta']['mean']:.3f}",
            flush=True,
        )
        by_layer.append(
            {
                "layer": L,
                "dist": slim_dist(dist),
                "centroid_lopo": cent,
                "probe": probe,
                "delta": slim_delta(delta),
            }
        )

    (OUT / "by_layer.json").write_text(json.dumps(by_layer, indent=2))
    lines = [
        "layer,l2_wc,l2_wg,l2_cg,ratio,wilcox_p,frac_wc_lt_wg,"
        "cos_wc,cos_wg,probe3,probe_visg,probe_cfwk,cent3,cent_visg,cent_cfwk,"
        "delta_cos,delta_null,delta_p,delta_lopo"
    ]
    for r in by_layer:
        d, p, c, dt = r["dist"], r["probe"], r["centroid_lopo"], r["delta"]
        lines.append(
            f"{r['layer']},{d['l2_wk_cf']['mean']:.4f},{d['l2_wk_g']['mean']:.4f},"
            f"{d['l2_cf_g']['mean']:.4f},{d['ratio_wc_over_to_g']['mean']:.4f},"
            f"{d['wilcoxon_dWC_lt_dWG']['p']:.4e},{d['frac_dWC_lt_dWG']:.4f},"
            f"{d['cos_wk_cf']['mean']:.4f},{d['cos_wk_g']['mean']:.4f},"
            f"{p['3way']['balanced_acc']:.4f},{p['vis_vs_gauss']['balanced_acc']:.4f},"
            f"{p['cf_vs_wk']['balanced_acc']:.4f},{c['3way']:.4f},{c['vis_vs_gauss']:.4f},"
            f"{c['cf_vs_wk']:.4f},{dt['mean_pairwise_cos_delta']:.4f},"
            f"{dt['null_mean']:.4f},{dt['perm_p_ge_obs']:.4f},"
            f"{dt['lopo_cos_to_mean_delta']['mean']:.4f}"
        )
    (OUT / "by_layer.csv").write_text("\n".join(lines) + "\n")
    plot_all(by_layer, OUT / "wk_cf_gauss_by_layer.png")

    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
