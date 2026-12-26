#!/usr/bin/env python3
"""Severity-parameter extrapolation to h(clear), all decoder layers.

Same 5 MMBench examples and dense real-parameter grids as the L16 curve-fit.
One forward dumps mean image-token and last-token HS at every layer.

Per layer × site, fit ĥ(0) from corrupted points only:
  poly1 / poly2 / poly3, shared-b exponential, linear ends,
  and linear LS on the ImageNet-C severity index 1..5.
Compare to the mildest observed h(t).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model  # noqa: E402
from run_vlm_robustbench_reason50_top3_allsev_allaugs import resize_max  # noqa: E402
from infer_utils import DATASET_CONFIGS, process_prompt_generic  # noqa: E402
from run_mmbench_all_layers_recover_clear import (  # noqa: E402
    extract_all_layers,
    load_same_examples,
)
from run_mmbench_L16_severity_param_curve_fit import (  # noqa: E402
    AUG_GRIDS,
    AUG_SEED,
    MAX_SIDE,
    SCALAR_MODELS,
    apply_aug,
    exp_shared_b_extrap_h0,
    fit_scalar,
    poly_extrap_h0,
    strength,
)
from run_mmbench_L16_extrapolate_clear_from_severity import (  # noqa: E402
    linear_extrap_to_zero,
    ls_fit_intercept,
)

OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_all_layers_severity_extrap")
SITES = ("img_mean", "last")
HIGHLIGHT = [6, 8, 12, 16, 20, 24, 26, 27, 28]


def cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def nearest_grid_index(values, target):
    arr = np.asarray(values, dtype=np.float64)
    i = int(np.argmin(np.abs(arr - float(target))))
    if abs(arr[i] - float(target)) > 1e-6:
        return None
    return i


def analyze_layer(bank, L: int, site: str) -> dict:
    dense_rows = []
    sev_rows = []
    scalar_r2 = {name: [] for name in SCALAR_MODELS}

    for ex in bank:
        h_cl = ex["clear"][site][L]
        for aug, cfg in AUG_GRIDS.items():
            pack = ex["augs"][aug]
            Hs = pack[site][:, L, :]  # [n_p, d]
            ts = pack["t"]
            pvals = pack["pvals"]
            order = np.argsort(ts)
            ts_s = ts[order]
            H_s = Hs[order]

            fits = fit_scalar(ts_s, [float(np.linalg.norm(h - h_cl)) for h in H_s])
            for name in SCALAR_MODELS:
                if np.isfinite(fits[name]["r2"]):
                    scalar_r2[name].append(fits[name]["r2"])

            rec = {"aug": aug, "mmbench_index": ex["mmbench_index"]}
            for deg in (1, 2, 3):
                h0 = poly_extrap_h0(ts_s, H_s, deg)
                rec[f"poly{deg}"] = {
                    "cos": cos(h0, h_cl),
                    "l2": float(np.linalg.norm(h0 - h_cl)),
                }
            h0e, b_opt, rss = exp_shared_b_extrap_h0(ts_s, H_s)
            rec["exp"] = {
                "cos": cos(h0e, h_cl),
                "l2": float(np.linalg.norm(h0e - h_cl)),
                "b": float(b_opt),
            }
            rec["mildest"] = {
                "cos": cos(H_s[0], h_cl),
                "l2": float(np.linalg.norm(H_s[0] - h_cl)),
                "t": float(ts_s[0]),
            }
            h0_2 = H_s[0] + (0.0 - ts_s[0]) / (ts_s[-1] - ts_s[0]) * (H_s[-1] - H_s[0])
            rec["lin_ends"] = {
                "cos": cos(h0_2, h_cl),
                "l2": float(np.linalg.norm(h0_2 - h_cl)),
            }
            dense_rows.append(rec)

            # ImageNet-C sev index 1..5 using matching grid points
            Hsev, sevs = [], []
            for s, bp in enumerate(cfg["bench_sev"], start=1):
                gi = nearest_grid_index(pvals, bp)
                if gi is None:
                    continue
                Hsev.append(Hs[gi])
                sevs.append(float(s))
            if len(Hsev) >= 2:
                Hsev = np.stack(Hsev, 0)
                sevs = np.asarray(sevs)
                h_ls = ls_fit_intercept(sevs, Hsev)
                h15 = linear_extrap_to_zero(Hsev[0], sevs[0], Hsev[-1], sevs[-1])
                sev_rows.append(
                    {
                        "aug": aug,
                        "cos_s1": cos(Hsev[0], h_cl),
                        "cos_ls": cos(h_ls, h_cl),
                        "cos_15": cos(h15, h_cl),
                        "l2_s1": float(np.linalg.norm(Hsev[0] - h_cl)),
                        "l2_ls": float(np.linalg.norm(h_ls - h_cl)),
                    }
                )

    def mean_cos(rows, key):
        return float(np.nanmean([r[key]["cos"] for r in rows]))

    def frac_beats(rows, method):
        return float(
            np.mean([r[method]["cos"] > r["mildest"]["cos"] + 1e-6 for r in rows])
        )

    out = {
        "layer": L,
        "site": site,
        "n_dense": len(dense_rows),
        "n_sev": len(sev_rows),
        "dense": {
            "mildest": mean_cos(dense_rows, "mildest"),
            "lin_ends": mean_cos(dense_rows, "lin_ends"),
            "poly1": mean_cos(dense_rows, "poly1"),
            "poly2": mean_cos(dense_rows, "poly2"),
            "poly3": mean_cos(dense_rows, "poly3"),
            "exp": mean_cos(dense_rows, "exp"),
            "frac_poly1_beats_mild": frac_beats(dense_rows, "poly1"),
            "frac_poly2_beats_mild": frac_beats(dense_rows, "poly2"),
            "frac_exp_beats_mild": frac_beats(dense_rows, "exp"),
        },
        "sev_index": {
            "s1": float(np.nanmean([r["cos_s1"] for r in sev_rows])) if sev_rows else float("nan"),
            "ls_h0": float(np.nanmean([r["cos_ls"] for r in sev_rows])) if sev_rows else float("nan"),
            "pair_1_5": float(np.nanmean([r["cos_15"] for r in sev_rows])) if sev_rows else float("nan"),
            "frac_ls_beats_s1": float(
                np.mean([r["cos_ls"] > r["cos_s1"] + 1e-6 for r in sev_rows])
            )
            if sev_rows
            else float("nan"),
        },
        "scalar_r2": {k: float(np.nanmean(v)) if v else float("nan") for k, v in scalar_r2.items()},
    }
    return out


def plot_curves(by_site: dict, path: Path):
    methods = [
        ("mildest", "#333333", "-"),
        ("poly1", "#1f77b4", "-"),
        ("poly2", "#2ca02c", "-"),
        ("exp", "#d62728", "-"),
        ("lin_ends", "#9467bd", "--"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex="col")

    for col, site in enumerate(SITES):
        rows = by_site[site]
        xs = [r["layer"] for r in rows]
        ax = axes[0, col]
        for name, color, ls in methods:
            ax.plot(xs, [r["dense"][name] for r in rows], color=color, ls=ls, lw=2, label=name)
        ax.axvline(16, color="0.75", ls="--", lw=0.8)
        ax.axvline(27, color="0.75", ls=":", lw=0.8)
        ax.set_title(f"{site}: cos(ĥ(0), h_clear)")
        ax.set_ylabel("cosine")
        ax.legend(fontsize=7, ncol=2)
        ax.set_ylim(0.85, 1.005)

        ax = axes[1, col]
        ax.plot(xs, [r["dense"]["frac_poly1_beats_mild"] for r in rows], color="#1f77b4", lw=2, label="poly1 > mildest")
        ax.plot(xs, [r["dense"]["frac_exp_beats_mild"] for r in rows], color="#d62728", lw=2, label="exp > mildest")
        ax.plot(xs, [r["sev_index"]["frac_ls_beats_s1"] for r in rows], color="#ff7f0e", lw=2, label="sev-LS > sev1")
        ax.axhline(0.5, color="0.7", lw=0.8)
        ax.axvline(16, color="0.75", ls="--", lw=0.8)
        ax.axvline(27, color="0.75", ls=":", lw=0.8)
        ax.set_xlabel("layer")
        ax.set_ylabel("fraction beating observed")
        ax.set_title(f"{site}: does extrapolation beat the mildest point?")
        ax.legend(fontsize=7)
        ax.set_ylim(-0.02, 1.02)

    fig.suptitle(
        "Extrapolate ĥ(0)≈h_clear from h(t), t>0  |  5 MMBench × 6 augs, dense real param",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scalar_r2(img_rows: list, path: Path):
    xs = [r["layer"] for r in img_rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colors = {
        "linear": "#7f7f7f",
        "quadratic": "#2ca02c",
        "exponential": "#d62728",
        "power": "#9467bd",
        "sat_exp": "#ff7f0e",
    }
    for name, color in colors.items():
        ax.plot(xs, [r["scalar_r2"][name] for r in img_rows], color=color, lw=2, label=name)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("mean R² of ||h(t)−h_clear|| vs t")
    ax.set_title("Distance-curve shape (mean image tokens)")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    OUT.mkdir(parents=True, exist_ok=True)

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    picks = load_same_examples(dataset)
    print("examples:", [(p["mmbench_index"], p["L2-category"]) for p in picks], flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    model.eval()

    bank = []
    n_layers = None
    for pi, pick in enumerate(picks):
        row = pick["row"]
        mm_idx = pick["mmbench_index"]
        prompt, _ = process_prompt_generic(row, ds_cfg, prompt_suffix)
        clean = row["image"]
        if not isinstance(clean, Image.Image):
            clean = Image.open(clean).convert("RGB")
        else:
            clean = clean.convert("RGB")
        clean = resize_max(clean, MAX_SIDE)

        ex_dir = OUT / f"ex{pi}_{mm_idx}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{pi+1}/{len(picks)}] {mm_idx} {pick['L2-category']} ===", flush=True)

        hs_clear = extract_all_layers(model, processor, clean, prompt)
        if n_layers is None:
            n_layers = int(hs_clear["n_hs"]) - 1
            print(f"  n_layers={n_layers} n_img={hs_clear['n_img']}", flush=True)

        packed = {
            "mmbench_index": mm_idx,
            "L2-category": pick["L2-category"],
            "clear": {"img_mean": hs_clear["img_mean"], "last": hs_clear["last"]},
            "augs": {},
        }
        n_done = 0
        for aug, cfg in AUG_GRIDS.items():
            img_rows, last_rows, ts, pvals = [], [], [], []
            for pval in cfg["values"]:
                t = strength(aug, pval)
                if t <= 0:
                    continue
                img = apply_aug(clean, aug, pval)
                hs = extract_all_layers(model, processor, img, prompt)
                img_rows.append(hs["img_mean"])
                last_rows.append(hs["last"])
                ts.append(float(t))
                pvals.append(float(pval))
                n_done += 1
            packed["augs"][aug] = {
                "img_mean": np.stack(img_rows, 0),  # [n_p, n_hs, d]
                "last": np.stack(last_rows, 0),
                "t": np.asarray(ts, dtype=np.float64),
                "pvals": np.asarray(pvals, dtype=np.float64),
            }
            np.save(ex_dir / f"{aug}_img.npy", packed["augs"][aug]["img_mean"])
            np.save(ex_dir / f"{aug}_last.npy", packed["augs"][aug]["last"])
            np.save(ex_dir / f"{aug}_t.npy", packed["augs"][aug]["t"])
            print(f"  {aug:15s} n={len(ts)}", flush=True)
        np.save(ex_dir / "clear_img.npy", packed["clear"]["img_mean"])
        np.save(ex_dir / "clear_last.npy", packed["clear"]["last"])
        bank.append(packed)
        print(f"  extracted {n_done + 1} images", flush=True)

    by_site = {}
    for site in SITES:
        rows = [analyze_layer(bank, L, site) for L in range(1, n_layers + 1)]
        by_site[site] = rows

    (OUT / "by_layer.json").write_text(json.dumps(by_site, indent=2))
    lines = [
        "site,layer,mildest,poly1,poly2,poly3,exp,lin_ends,"
        "frac_poly1_beats,frac_exp_beats,sev_s1,sev_ls,sev_15,frac_ls_beats_s1,"
        "r2_linear,r2_power,r2_satexp"
    ]
    for site, rows in by_site.items():
        for r in rows:
            d, s = r["dense"], r["sev_index"]
            lines.append(
                f"{site},{r['layer']},{d['mildest']:.6f},{d['poly1']:.6f},{d['poly2']:.6f},"
                f"{d['poly3']:.6f},{d['exp']:.6f},{d['lin_ends']:.6f},"
                f"{d['frac_poly1_beats_mild']:.4f},{d['frac_exp_beats_mild']:.4f},"
                f"{s['s1']:.6f},{s['ls_h0']:.6f},{s['pair_1_5']:.6f},{s['frac_ls_beats_s1']:.4f},"
                f"{r['scalar_r2']['linear']:.4f},{r['scalar_r2']['power']:.4f},{r['scalar_r2']['sat_exp']:.4f}"
            )
    (OUT / "by_layer.csv").write_text("\n".join(lines) + "\n")

    plot_curves(by_site, OUT / "extrap_clear_by_layer.png")
    plot_scalar_r2(by_site["img_mean"], OUT / "distance_curve_r2_by_layer.png")

    print("\n=== HIGHLIGHT img_mean / last  (cos ĥ0 vs mildest) ===", flush=True)
    for L in HIGHLIGHT:
        if L > n_layers:
            continue
        for site in SITES:
            r = by_site[site][L - 1]
            d, s = r["dense"], r["sev_index"]
            print(
                f"L{L:02d} {site:8s}  mild={d['mildest']:.3f}  poly1={d['poly1']:.3f}  "
                f"poly2={d['poly2']:.3f}  exp={d['exp']:.3f}  "
                f"beat_poly1={d['frac_poly1_beats_mild']:.2f}  "
                f"sevLS={s['ls_h0']:.3f} vs s1={s['s1']:.3f} beat={s['frac_ls_beats_s1']:.2f}  "
                f"R²pow={r['scalar_r2']['power']:.2f} lin={r['scalar_r2']['linear']:.2f}",
                flush=True,
            )

    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
