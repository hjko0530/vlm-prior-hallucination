#!/usr/bin/env python3
"""Dense-parameter fits: is h(corrupt(p)) linear / quadratic / exponential in the
*actual* aug parameter (not severity index 1..5)?

Benchmark severity is ImageNet-C style: sev∈{1..5} indexes a fixed schedule
(SEVERITY_PARAMS). Those schedules are often nonlinear in the real knob
(e.g. brightness_up=[1.3,1.5,1.7,2.0,2.5], motion_blur=[5,7,9,11,15]).

Here we:
  1. Sample many parameter values along each aug's real axis (incl. near-clear).
  2. Fit ||h(p)-h_clear|| with linear / quadratic / exp / power / sat-exp.
  3. Fit vector models on p> p_clear only and extrapolate ĥ(p_clear) ≈ h_clear.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from datasets import load_dataset
from PIL import Image
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    load_model,
)
from run_vlm_robustbench_reason50_img_token_steer_swap import image_token_index  # noqa: E402
from run_vlm_robustbench_reason50_top3_allsev_allaugs import resize_max  # noqa: E402
import aug as vr_aug  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

TSNE_MANIFEST = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_tsne_corrupt_plus_gauss/manifest.json")
OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_severity_param_curve_fit")

LAYER = 16
MAX_SIDE = 768
AUG_SEED = 42
# use first 3 examples for denser sweeps (still 6 augs × ~12–15 pts)
N_EXAMPLES = 3

# Real parameter grids. t=0 is the identity / clear end of the knob.
# We still always extract true h_clear separately.
AUG_GRIDS = {
    "fog": {
        "param": "intensity",
        "clear_value": 0.0,
        "values": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "bench_sev": vr_aug.SEVERITY_PARAMS["fog"],
    },
    "frost": {
        "param": "intensity",
        "clear_value": 0.0,
        "values": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "bench_sev": vr_aug.SEVERITY_PARAMS["frost"],
    },
    "salt_pepper": {
        "param": "amount",
        "clear_value": 0.0,
        "values": [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
        "bench_sev": vr_aug.SEVERITY_PARAMS["salt_pepper"],
    },
    "grid_mask": {
        "param": "ratio",
        "clear_value": 0.0,
        "values": [0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.28, 0.3],
        "bench_sev": vr_aug.SEVERITY_PARAMS["grid_mask"],
    },
    "brightness_up": {
        "param": "factor",
        "clear_value": 1.0,
        "values": [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.85, 2.0, 2.25, 2.5],
        "bench_sev": vr_aug.SEVERITY_PARAMS["brightness_up"],
    },
    "motion_blur": {
        "param": "ksize",
        "clear_value": 0.0,  # sentinel; blur not applied at 0
        "values": [3, 5, 7, 9, 11, 13, 15],  # must be odd >=3
        "bench_sev": vr_aug.SEVERITY_PARAMS["motion_blur"],
    },
}


def cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def strength(aug: str, pval: float) -> float:
    """Scalar strength with 0 = clear end of knob."""
    clear = AUG_GRIDS[aug]["clear_value"]
    if aug == "brightness_up":
        return float(pval) - float(clear)  # factor-1
    if aug == "motion_blur":
        return float(pval)  # ksize; clear handled separately as 0
    return float(pval) - float(clear)


@torch.no_grad()
def mean_img_hs(model, processor, image, prompt, layer: int) -> np.ndarray:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos = image_token_index(model, inputs)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[int(layer)][0, pos.to(out.hidden_states[int(layer)].device), :]
    vec = h.float().mean(0).detach().cpu().numpy()
    del out
    return np.ascontiguousarray(vec, dtype=np.float32)


def apply_aug(clean: Image.Image, aug: str, pval: float) -> Image.Image:
    pname = AUG_GRIDS[aug]["param"]
    if aug == "motion_blur" and float(pval) < 3:
        return clean.copy()
    params = {pname: pval}
    if aug == "motion_blur":
        params[pname] = int(pval)
    augmenter = make_augmenter(aug, params, AUG_SEED)
    return augmenter([clean], 0)[0]


# ---- scalar curve models for d(t)=||h-h_clear|| ----
def m_linear(t, a):
    return a * t


def m_quad(t, a, b):
    return a * t + b * t**2


def m_exp(t, a, b):
    return a * (np.exp(b * t) - 1.0)


def m_power(t, a, b):
    return a * np.power(np.maximum(t, 1e-12), b)


def m_satexp(t, a, b):
    return a * (1.0 - np.exp(-b * t))


SCALAR_MODELS = {
    "linear": (m_linear, [1.0]),
    "quadratic": (m_quad, [1.0, 0.1]),
    "exponential": (m_exp, [1.0, 0.5]),
    "power": (m_power, [1.0, 1.0]),
    "sat_exp": (m_satexp, [20.0, 1.0]),
}


def fit_scalar(t, d):
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    out = {}
    for name, (fn, p0) in SCALAR_MODELS.items():
        try:
            popt, _ = curve_fit(fn, t, d, p0=p0, maxfev=20000)
            pred = fn(t, *popt)
            ss_res = float(np.sum((d - pred) ** 2))
            ss_tot = float(np.sum((d - d.mean()) ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            rmse = float(np.sqrt(np.mean((d - pred) ** 2)))
            out[name] = {
                "params": [float(x) for x in popt],
                "r2": float(r2),
                "rmse": rmse,
            }
        except Exception as e:
            out[name] = {"params": None, "r2": float("nan"), "rmse": float("nan"), "error": str(e)}
    return out


def poly_extrap_h0(t, H, degree: int):
    """Fit each dim: h(t)=sum_{k=0}^deg c_k t^k on observed t; return c_0."""
    t = np.asarray(t, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    # Vandermonde
    V = np.vstack([t**k for k in range(degree + 1)]).T  # [n, deg+1]
    # least squares: V C = H  → C [deg+1, d]
    C, *_ = np.linalg.lstsq(V, H, rcond=None)
    return C[0].astype(np.float32)


def exp_shared_b_extrap_h0(t, H, b_grid=None):
    """h(t) ≈ h0 + a * (exp(b t)-1); share b, LS for h0,a per dim; pick best b by residual."""
    t = np.asarray(t, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    if b_grid is None:
        b_grid = np.concatenate(
            [np.linspace(0.05, 3.0, 40), np.linspace(-1.0, -0.05, 20)]
        )
    best = None
    for b in b_grid:
        f = np.exp(b * t) - 1.0
        # design [1, f]
        V = np.column_stack([np.ones_like(t), f])
        C, residual, *_ = np.linalg.lstsq(V, H, rcond=None)
        # residual may be empty if underdetermined
        if residual.size:
            rss = float(residual.sum())
        else:
            rss = float(np.sum((H - V @ C) ** 2))
        if best is None or rss < best[0]:
            best = (rss, float(b), C[0].astype(np.float32))
    return best[2], best[1], best[0]


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )
    OUT.mkdir(parents=True, exist_ok=True)

    # document benchmark severity schedules
    bench_doc = {
        aug: {
            "param": cfg["param"],
            "severity_1to5_param_values": list(cfg["bench_sev"]),
            "note": "sev index → these param values (often uneven spacing)",
        }
        for aug, cfg in AUG_GRIDS.items()
    }
    (OUT / "benchmark_severity_schedules.json").write_text(json.dumps(bench_doc, indent=2))

    manifest = json.loads(TSNE_MANIFEST.read_text())
    examples = manifest["examples"][:N_EXAMPLES]
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    model, processor = load_model(DEFAULT_MODEL)
    model.eval()

    all_curves = []
    all_extrap = []

    for ex in examples:
        mm_idx = int(ex["mmbench_index"])
        row = dataset[int(ex["dataset_i"])]
        prompt, _ = process_prompt_generic(row, ds_cfg, prompt_suffix)
        clean = row["image"]
        if not isinstance(clean, Image.Image):
            clean = Image.open(clean).convert("RGB")
        else:
            clean = clean.convert("RGB")
        clean = resize_max(clean, MAX_SIDE)

        print(f"\n=== {mm_idx} ===", flush=True)
        h_clear = mean_img_hs(model, processor, clean, prompt, LAYER)
        ex_dir = OUT / f"ex_{mm_idx}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        np.save(ex_dir / "h_clear.npy", h_clear)

        for aug, cfg in AUG_GRIDS.items():
            ts, ds, Hs, pvals = [], [], [], []
            for pval in cfg["values"]:
                img = apply_aug(clean, aug, pval)
                h = mean_img_hs(model, processor, img, prompt, LAYER)
                t = strength(aug, pval)
                if t <= 0:
                    continue
                ts.append(t)
                ds.append(float(np.linalg.norm(h - h_clear)))
                Hs.append(h)
                pvals.append(float(pval))
            ts = np.asarray(ts)
            ds = np.asarray(ds)
            H = np.stack(Hs, 0)
            np.save(ex_dir / f"h_{aug}_dense.npy", H)
            np.save(ex_dir / f"t_{aug}.npy", ts)

            fits = fit_scalar(ts, ds)
            best_name = max(
                (n for n in fits if np.isfinite(fits[n]["r2"])),
                key=lambda n: fits[n]["r2"],
                default=None,
            )
            curve_rec = {
                "mmbench_index": mm_idx,
                "aug": aug,
                "param": cfg["param"],
                "pvals": pvals,
                "t": ts.tolist(),
                "l2_to_clear": ds.tolist(),
                "cos_to_clear": [cos(h, h_clear) for h in Hs],
                "scalar_fits": fits,
                "best_scalar": best_name,
                "best_r2": fits[best_name]["r2"] if best_name else None,
            }
            all_curves.append(curve_rec)

            # vector extrapolation to t=0 using only corrupted points
            extrap = {"mmbench_index": mm_idx, "aug": aug}
            for deg in [1, 2, 3]:
                h0 = poly_extrap_h0(ts, H, deg)
                extrap[f"poly{deg}"] = {
                    "cos": cos(h0, h_clear),
                    "l2": float(np.linalg.norm(h0 - h_clear)),
                }
            h0e, b_opt, rss = exp_shared_b_extrap_h0(ts, H)
            extrap["exp_shared_b"] = {
                "b": b_opt,
                "cos": cos(h0e, h_clear),
                "l2": float(np.linalg.norm(h0e - h_clear)),
                "rss": float(rss),
            }
            # baselines: mildest observed
            extrap["obs_mildest"] = {
                "cos": cos(H[0], h_clear),
                "l2": float(ds[0]),
                "t": float(ts[0]),
            }
            # linear 2-point from mildest & strongest (in t)
            h0_2 = H[0] + (0 - ts[0]) / (ts[-1] - ts[0]) * (H[-1] - H[0])
            extrap["lin_ends"] = {
                "cos": cos(h0_2, h_clear),
                "l2": float(np.linalg.norm(h0_2 - h_clear)),
            }
            all_extrap.append(extrap)

            print(
                f"  {aug:15s} n={len(ts)} best_d(t)={best_name} R²={fits[best_name]['r2']:.3f}  "
                f"extrap cos: poly1={extrap['poly1']['cos']:.3f} "
                f"poly2={extrap['poly2']['cos']:.3f} "
                f"exp={extrap['exp_shared_b']['cos']:.3f} "
                f"mild={extrap['obs_mildest']['cos']:.3f}",
                flush=True,
            )

            # per-aug plot
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            ax = axes[0]
            ax.plot(ts, ds, "o", color="#1f77b4", label="observed ||Δh||")
            tt = np.linspace(0, float(ts.max()) * 1.05, 200)
            for name, color in [
                ("linear", "#7f7f7f"),
                ("quadratic", "#2ca02c"),
                ("exponential", "#d62728"),
                ("power", "#9467bd"),
                ("sat_exp", "#ff7f0e"),
            ]:
                if fits[name]["params"] is None:
                    continue
                fn = SCALAR_MODELS[name][0]
                ax.plot(
                    tt,
                    fn(tt, *fits[name]["params"]),
                    color=color,
                    lw=1.5,
                    label=f"{name} R²={fits[name]['r2']:.3f}",
                )
            # mark benchmark sev params
            for i, bp in enumerate(cfg["bench_sev"], start=1):
                bt = strength(aug, bp)
                if bt > 0:
                    ax.axvline(bt, color="0.85", lw=0.8)
                    ax.text(bt, ax.get_ylim()[1] if False else ds.max(), f"s{i}", fontsize=7, rotation=90, va="bottom")
            ax.set_xlabel(f"strength t ({cfg['param']} from clear)")
            ax.set_ylabel("||h(t) - h_clear||")
            ax.set_title(f"{mm_idx} {aug}: distance curve fits")
            ax.legend(fontsize=7, loc="best")

            ax = axes[1]
            methods = [
                ("mildest", extrap["obs_mildest"]["cos"]),
                ("lin_ends", extrap["lin_ends"]["cos"]),
                ("poly1", extrap["poly1"]["cos"]),
                ("poly2", extrap["poly2"]["cos"]),
                ("poly3", extrap["poly3"]["cos"]),
                ("exp", extrap["exp_shared_b"]["cos"]),
            ]
            ax.bar([m[0] for m in methods], [m[1] for m in methods], color="#4c78a8")
            ax.axhline(1.0, color="0.7", lw=0.8)
            ax.set_ylim(min(0.9, min(m[1] for m in methods) - 0.02), 1.005)
            ax.set_ylabel("cos(ĥ(0), h_clear)")
            ax.set_title("extrapolate to clear")
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()
            fig.savefig(ex_dir / f"fit_{aug}.png", dpi=140)
            plt.close(fig)

    # pooled summary
    def mean_extrap(key_path):
        vals = []
        for r in all_extrap:
            cur = r
            for k in key_path:
                cur = cur[k]
            vals.append(cur)
        return float(np.nanmean(vals))

    # best scalar model counts
    from collections import Counter

    best_counts = Counter(c["best_scalar"] for c in all_curves)
    mean_r2 = {
        name: float(
            np.nanmean([c["scalar_fits"][name]["r2"] for c in all_curves])
        )
        for name in SCALAR_MODELS
    }

    summary = {
        "layer": LAYER,
        "n_curves": len(all_curves),
        "benchmark_note": (
            "Severity 1..5 is an index into SEVERITY_PARAMS; spacing in the real "
            "parameter is often uneven (brightness_up, motion_blur, upsample, …)."
        ),
        "scalar_mean_r2": mean_r2,
        "scalar_best_counts": dict(best_counts),
        "extrap_mean_cos": {
            "obs_mildest": mean_extrap(["obs_mildest", "cos"]),
            "lin_ends": mean_extrap(["lin_ends", "cos"]),
            "poly1": mean_extrap(["poly1", "cos"]),
            "poly2": mean_extrap(["poly2", "cos"]),
            "poly3": mean_extrap(["poly3", "cos"]),
            "exp_shared_b": mean_extrap(["exp_shared_b", "cos"]),
        },
        "extrap_mean_l2": {
            "obs_mildest": mean_extrap(["obs_mildest", "l2"]),
            "lin_ends": mean_extrap(["lin_ends", "l2"]),
            "poly1": mean_extrap(["poly1", "l2"]),
            "poly2": mean_extrap(["poly2", "l2"]),
            "poly3": mean_extrap(["poly3", "l2"]),
            "exp_shared_b": mean_extrap(["exp_shared_b", "l2"]),
        },
        "frac_beats_mildest": {
            k: float(
                np.mean(
                    [
                        r[k]["cos"] > r["obs_mildest"]["cos"] + 1e-6
                        for r in all_extrap
                    ]
                )
            )
            for k in ["lin_ends", "poly1", "poly2", "poly3", "exp_shared_b"]
        },
        "by_aug": {},
    }
    for aug in AUG_GRIDS:
        sub_c = [c for c in all_curves if c["aug"] == aug]
        sub_e = [e for e in all_extrap if e["aug"] == aug]
        summary["by_aug"][aug] = {
            "best_scalar_mode": Counter(c["best_scalar"] for c in sub_c).most_common(1)[0][0],
            "mean_r2": {
                n: float(np.nanmean([c["scalar_fits"][n]["r2"] for c in sub_c]))
                for n in SCALAR_MODELS
            },
            "extrap_cos": {
                k: float(np.nanmean([e[k]["cos"] for e in sub_e]))
                for k in ["obs_mildest", "poly1", "poly2", "poly3", "exp_shared_b", "lin_ends"]
            },
        }

    (OUT / "curves.json").write_text(json.dumps(all_curves, indent=2))
    (OUT / "extrap.json").write_text(json.dumps(all_extrap, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # pooled bar
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(summary["extrap_mean_cos"].keys())
    vals = [summary["extrap_mean_cos"][n] for n in names]
    ax.bar(names, vals, color="#4c78a8")
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.set_ylim(0.92, 1.005)
    ax.set_ylabel("mean cos(ĥ(0), h_clear)")
    ax.set_title("Dense-param fits: extrapolate to clear (L16 mean imgTok)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT / "extrap_method_compare.png", dpi=150)
    plt.close(fig)

    # R² compare
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(mean_r2.keys())
    ax.bar(names, [mean_r2[n] for n in names], color="#f58518")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean R² for ||Δh||(t)")
    ax.set_title("Which curve fits distance-to-clear vs strength?")
    fig.tight_layout()
    fig.savefig(OUT / "scalar_r2_compare.png", dpi=150)
    plt.close(fig)

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
