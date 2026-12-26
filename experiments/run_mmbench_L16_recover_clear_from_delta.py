#!/usr/bin/env python3
"""Does v = h(corrupt) − h(corrupt+σ) recover h(clear)?

Reuse L16 mean-image-token HS from the prior t-SNE dump.
For each example × corrupt_type × σ>0:

  h_cl, h_c, h_cn
  v = h_c − h_cn

Report cosine similarities among {h_cl, h_c, h_cn}, and whether
  h_+ (γ) = h_c + γ v     (steering / recovery direction)
  h_- (γ) = h_c − γ v     (literal minus-γ form)
approximate h_cl, via γ-sweep and closed-form L2-optimal γ.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

import matplotlib.pyplot as plt
import numpy as np

TSNE_OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_tsne_corrupt_plus_gauss")
OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_recover_clear_from_delta")

CORRUPT_TYPES = [
    "frost",
    "fog",
    "grid_mask",
    "motion_blur",
    "brightness_up",
    "salt_pepper",
]
GAUSS_SCALES = [0, 80, 160, 240, 320]
GAMMAS = np.concatenate(
    [
        np.linspace(-2.0, 4.0, 61),
        np.array([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0]),
    ]
)
GAMMAS = np.unique(np.round(GAMMAS, 4))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def point_index(corrupt_type: str, gauss: int) -> int:
    """Match order in run_mmbench_L16_tsne_corrupt_plus_gauss.build_conditions."""
    g_i = GAUSS_SCALES.index(int(gauss))
    if corrupt_type == "clear":
        return g_i
    t_i = CORRUPT_TYPES.index(corrupt_type)
    return len(GAUSS_SCALES) + t_i * len(GAUSS_SCALES) + g_i


def best_gamma_l2(h_target: np.ndarray, h0: np.ndarray, v: np.ndarray) -> float:
    """γ* = argmin_γ ||h_target − (h0 + γ v)||_2."""
    vv = float(np.dot(v, v))
    if vv < 1e-12:
        return 0.0
    return float(np.dot(h_target - h0, v) / vv)


def sweep_gamma(h_cl, h_c, v, gammas):
    rows = []
    for g in gammas:
        h_plus = h_c + float(g) * v
        h_minus = h_c - float(g) * v
        rows.append(
            {
                "gamma": float(g),
                "cos_plus": cos(h_plus, h_cl),
                "cos_minus": cos(h_minus, h_cl),
                "l2_plus": float(np.linalg.norm(h_plus - h_cl)),
                "l2_minus": float(np.linalg.norm(h_minus - h_cl)),
            }
        )
    return rows


def plot_gamma_curves(records, path: Path, title: str):
    """Mean±std cos(h_hat, h_clear) vs γ, pooled over conditions."""
    by_g = {}
    for r in records:
        for row in r["gamma_sweep"]:
            by_g.setdefault(row["gamma"], {"plus": [], "minus": []})
            by_g[row["gamma"]]["plus"].append(row["cos_plus"])
            by_g[row["gamma"]]["minus"].append(row["cos_minus"])

    gs = sorted(by_g.keys())
    plus_m = np.array([np.nanmean(by_g[g]["plus"]) for g in gs])
    plus_s = np.array([np.nanstd(by_g[g]["plus"]) for g in gs])
    minus_m = np.array([np.nanmean(by_g[g]["minus"]) for g in gs])
    minus_s = np.array([np.nanstd(by_g[g]["minus"]) for g in gs])

    # baseline references (same for all γ)
    cos_c = np.nanmean([r["cos_corrupt_clear"] for r in records])
    cos_cn = np.nanmean([r["cos_noisy_clear"] for r in records])

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.axhline(cos_c, color="0.4", ls="--", lw=1.0, label=f"cos(h_c, h_cl)={cos_c:.3f}")
    ax.axhline(cos_cn, color="0.6", ls=":", lw=1.0, label=f"cos(h_cn, h_cl)={cos_cn:.3f}")
    ax.plot(gs, plus_m, color="#1f77b4", lw=2.0, label="cos(h_c + γv, h_cl)")
    ax.fill_between(gs, plus_m - plus_s, plus_m + plus_s, color="#1f77b4", alpha=0.15)
    ax.plot(gs, minus_m, color="#d62728", lw=2.0, label="cos(h_c − γv, h_cl)")
    ax.fill_between(gs, minus_m - minus_s, minus_m + minus_s, color="#d62728", alpha=0.15)
    ax.axvline(0.0, color="0.8", lw=0.8)
    ax.set_xlabel("γ")
    ax.set_ylabel("cosine vs h(clear)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_improve_scatter(records, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    x = [r["cos_corrupt_clear"] for r in records]
    y = [r["best_plus"]["cos"] for r in records]
    colors = [r["sigma"] for r in records]
    sc = ax.scatter(x, y, c=colors, cmap="viridis", s=28, alpha=0.85, edgecolors="k", lw=0.3)
    lo = min(min(x), min(y)) - 0.02
    hi = max(max(x), max(y)) + 0.02
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("cos(h_corrupt, h_clear)")
    ax.set_ylabel("best cos(h_c + γv, h_clear)")
    ax.set_title("Does +γv move toward clear?")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("extra Gauss σ")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(records: list[dict]) -> dict:
    def mean(key):
        return float(np.nanmean([r[key] if not isinstance(r[key], dict) else np.nan for r in records]))

    return {
        "n": len(records),
        "mean_cos_corrupt_clear": float(np.nanmean([r["cos_corrupt_clear"] for r in records])),
        "mean_cos_noisy_clear": float(np.nanmean([r["cos_noisy_clear"] for r in records])),
        "mean_cos_corrupt_noisy": float(np.nanmean([r["cos_corrupt_noisy"] for r in records])),
        "mean_cos_v_to_clear_minus_corrupt": float(
            np.nanmean([r["cos_v_clear_minus_corrupt"] for r in records])
        ),
        "mean_best_plus_cos": float(np.nanmean([r["best_plus"]["cos"] for r in records])),
        "mean_best_minus_cos": float(np.nanmean([r["best_minus"]["cos"] for r in records])),
        "mean_l2opt_plus_cos": float(np.nanmean([r["l2opt_plus"]["cos"] for r in records])),
        "mean_l2opt_plus_gamma": float(np.nanmean([r["l2opt_plus"]["gamma"] for r in records])),
        "frac_plus_beats_corrupt": float(
            np.mean([r["best_plus"]["cos"] > r["cos_corrupt_clear"] + 1e-6 for r in records])
        ),
        "mean_delta_cos_plus_vs_corrupt": float(
            np.nanmean([r["best_plus"]["cos"] - r["cos_corrupt_clear"] for r in records])
        ),
        "by_sigma": {
            str(s): {
                "n": int(sum(1 for r in records if r["sigma"] == s)),
                "cos_c": float(
                    np.nanmean([r["cos_corrupt_clear"] for r in records if r["sigma"] == s])
                ),
                "best_plus": float(
                    np.nanmean([r["best_plus"]["cos"] for r in records if r["sigma"] == s])
                ),
                "l2opt_gamma": float(
                    np.nanmean([r["l2opt_plus"]["gamma"] for r in records if r["sigma"] == s])
                ),
                "cos_v_dir": float(
                    np.nanmean(
                        [r["cos_v_clear_minus_corrupt"] for r in records if r["sigma"] == s]
                    )
                ),
            }
            for s in GAUSS_SCALES
            if s > 0
        },
        "by_corrupt": {
            t: {
                "n": int(sum(1 for r in records if r["corrupt_type"] == t)),
                "cos_c": float(
                    np.nanmean([r["cos_corrupt_clear"] for r in records if r["corrupt_type"] == t])
                ),
                "best_plus": float(
                    np.nanmean([r["best_plus"]["cos"] for r in records if r["corrupt_type"] == t])
                ),
                "cos_v_dir": float(
                    np.nanmean(
                        [
                            r["cos_v_clear_minus_corrupt"]
                            for r in records
                            if r["corrupt_type"] == t
                        ]
                    )
                ),
            }
            for t in CORRUPT_TYPES
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((TSNE_OUT / "manifest.json").read_text())
    all_records = []

    for ex in manifest["examples"]:
        ex_dir = TSNE_OUT / ex["dir"]
        X = np.load(ex_dir / "hs_mean_img_L16.npy")
        h_cl = X[point_index("clear", 0)]
        ex_records = []

        for ctype in CORRUPT_TYPES:
            h_c = X[point_index(ctype, 0)]
            for sigma in GAUSS_SCALES:
                if sigma <= 0:
                    continue
                h_cn = X[point_index(ctype, sigma)]
                v = h_c - h_cn
                sweep = sweep_gamma(h_cl, h_c, v, GAMMAS)
                best_plus = max(sweep, key=lambda r: r["cos_plus"])
                best_minus = max(sweep, key=lambda r: r["cos_minus"])
                g_l2 = best_gamma_l2(h_cl, h_c, v)
                h_l2 = h_c + g_l2 * v

                rec = {
                    "mmbench_index": ex["mmbench_index"],
                    "L2-category": ex["L2-category"],
                    "corrupt_type": ctype,
                    "sigma": int(sigma),
                    "cos_corrupt_clear": cos(h_c, h_cl),
                    "cos_noisy_clear": cos(h_cn, h_cl),
                    "cos_corrupt_noisy": cos(h_c, h_cn),
                    "cos_v_clear_minus_corrupt": cos(v, h_cl - h_c),
                    "norm_v": float(np.linalg.norm(v)),
                    "norm_clear_minus_corrupt": float(np.linalg.norm(h_cl - h_c)),
                    "best_plus": {
                        "gamma": best_plus["gamma"],
                        "cos": best_plus["cos_plus"],
                        "l2": best_plus["l2_plus"],
                    },
                    "best_minus": {
                        "gamma": best_minus["gamma"],
                        "cos": best_minus["cos_minus"],
                        "l2": best_minus["l2_minus"],
                    },
                    "l2opt_plus": {
                        "gamma": g_l2,
                        "cos": cos(h_l2, h_cl),
                        "l2": float(np.linalg.norm(h_l2 - h_cl)),
                    },
                    "gamma_sweep": sweep,
                }
                ex_records.append(rec)
                all_records.append(rec)

        # drop heavy sweeps from per-example file? keep summary-only for disk
        slim = [{k: v for k, v in r.items() if k != "gamma_sweep"} for r in ex_records]
        (OUT / f"ex_{ex['mmbench_index']}_records.json").write_text(
            json.dumps(slim, indent=2)
        )
        plot_gamma_curves(
            ex_records,
            OUT / f"ex_{ex['mmbench_index']}_gamma_cos.png",
            f"L16 recover clear?  MMBench {ex['mmbench_index']} ({ex['L2-category']})\n"
            f"v = h(corrupt)−h(corrupt+σ)   mean image-token HS",
        )
        print(
            f"ex {ex['mmbench_index']}: "
            f"cos_c={np.mean([r['cos_corrupt_clear'] for r in ex_records]):.3f} "
            f"best+={np.mean([r['best_plus']['cos'] for r in ex_records]):.3f} "
            f"v·Δclear={np.mean([r['cos_v_clear_minus_corrupt'] for r in ex_records]):.3f}",
            flush=True,
        )

    summary = summarize(all_records)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # pooled plots
    plot_gamma_curves(
        all_records,
        OUT / "all_gamma_cos.png",
        "L16 recover clear? pooled (5 ex × 6 corrupt × 4 σ)\n"
        "v = h(corrupt)−h(corrupt+σ)   mean image-token HS",
    )
    plot_improve_scatter(all_records, OUT / "all_improve_scatter.png")

    # compact CSV-like table
    lines = [
        "mmbench,corrupt,sigma,cos_c,cos_cn,cos_c_cn,cos_v_dir,best_plus_g,best_plus_cos,l2opt_g,l2opt_cos,best_minus_g,best_minus_cos"
    ]
    for r in all_records:
        lines.append(
            f"{r['mmbench_index']},{r['corrupt_type']},{r['sigma']},"
            f"{r['cos_corrupt_clear']:.6f},{r['cos_noisy_clear']:.6f},{r['cos_corrupt_noisy']:.6f},"
            f"{r['cos_v_clear_minus_corrupt']:.6f},"
            f"{r['best_plus']['gamma']:.4f},{r['best_plus']['cos']:.6f},"
            f"{r['l2opt_plus']['gamma']:.4f},{r['l2opt_plus']['cos']:.6f},"
            f"{r['best_minus']['gamma']:.4f},{r['best_minus']['cos']:.6f}"
        )
    (OUT / "pairs.csv").write_text("\n".join(lines) + "\n")

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
