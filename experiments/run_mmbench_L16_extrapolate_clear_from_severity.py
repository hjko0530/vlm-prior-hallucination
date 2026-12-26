#!/usr/bin/env python3
"""Can h(corrupt(severity)) extrapolate to h(clear)?

For each example × corrupt type, extract L16 mean image-token HS at sev=1..5
and clear (sev=0). Test whether a severity trajectory predicts h(clear):

  linear 2-point:  ĥ(0) = h(s1) + (0-s1)/(s2-s1) * (h(s2)-h(s1))
  linear least-squares fit over sev∈{1..5}:  h(s) ≈ a + b*s  → ĥ(0)=a
  extrapolate from high sevs only (leave-one-out style checks)

Compare cos(ĥ(0), h_clear) and ||ĥ(0)-h_clear|| vs baselines h(s).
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
OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_extrapolate_clear_from_severity")

LAYER = 16
CORRUPT_TYPES = [
    "frost",
    "fog",
    "grid_mask",
    "motion_blur",
    "brightness_up",
    "salt_pepper",
]
SEVERITIES = [1, 2, 3, 4, 5]
MAX_SIDE = 768
AUG_SEED = 42


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


@torch.no_grad()
def mean_img_token_hs(model, processor, image, prompt, layer: int) -> np.ndarray:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos = image_token_index(model, inputs)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[int(layer)][0, pos.to(out.hidden_states[int(layer)].device), :]
    vec = h.float().mean(0).detach().cpu().numpy()
    del out
    return np.ascontiguousarray(vec, dtype=np.float32)


def linear_extrap_to_zero(h_a: np.ndarray, s_a: float, h_b: np.ndarray, s_b: float) -> np.ndarray:
    """ĥ(0) from two severity points."""
    return h_a + (0.0 - s_a) / (s_b - s_a) * (h_b - h_a)


def ls_fit_intercept(sevs: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Fit H(s) ≈ a + b*s independently per dim; return a = ĥ(0).

    H: [n_sev, d]
    """
    s = sevs.astype(np.float64)
    s_mean = s.mean()
    s_var = float(((s - s_mean) ** 2).sum())
    if s_var < 1e-12:
        return H.mean(0)
    # b = cov(s,H)/var(s); a = mean(H) - b*mean(s)
    H64 = H.astype(np.float64)
    b = ((s - s_mean)[:, None] * (H64 - H64.mean(0))).sum(0) / s_var
    a = H64.mean(0) - b * s_mean
    return a.astype(np.float32)


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(TSNE_MANIFEST.read_text())
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    model.eval()

    all_records = []
    cache = {}  # (mm_idx, aug, sev) -> vec ; sev=0 is clear

    for ex in manifest["examples"]:
        mm_idx = int(ex["mmbench_index"])
        di = int(ex["dataset_i"])
        row = dataset[di]
        prompt, _ = process_prompt_generic(row, ds_cfg, prompt_suffix)
        clean = row["image"]
        if not isinstance(clean, Image.Image):
            clean = Image.open(clean).convert("RGB")
        else:
            clean = clean.convert("RGB")
        clean = resize_max(clean, MAX_SIDE)

        print(f"\n=== {mm_idx} {ex['L2-category']} ===", flush=True)
        h_clear = mean_img_token_hs(model, processor, clean, prompt, LAYER)
        cache[(mm_idx, "clear", 0)] = h_clear

        for ctype in CORRUPT_TYPES:
            Hs = []
            sevs_ok = []
            for sev in SEVERITIES:
                params = vr_aug.get_aug_params(ctype, sev)
                augmenter = make_augmenter(ctype, params, AUG_SEED)
                img = augmenter([clean], 0)[0]
                h = mean_img_token_hs(model, processor, img, prompt, LAYER)
                cache[(mm_idx, ctype, sev)] = h
                Hs.append(h)
                sevs_ok.append(sev)
            H = np.stack(Hs, 0)
            sevs = np.asarray(sevs_ok, dtype=np.float64)

            # trajectory metrics vs clear
            traj = []
            for sev, h in zip(sevs_ok, Hs):
                traj.append(
                    {
                        "severity": int(sev),
                        "cos_clear": cos(h, h_clear),
                        "l2_clear": float(np.linalg.norm(h - h_clear)),
                    }
                )

            # linear LS over all sevs → ĥ(0)
            h_ls = ls_fit_intercept(sevs, H)
            # 2-point extrapolations
            pairs = [(1, 3), (1, 5), (2, 4), (3, 5), (1, 2)]
            pair_results = []
            for s1, s2 in pairs:
                h1 = cache[(mm_idx, ctype, s1)]
                h2 = cache[(mm_idx, ctype, s2)]
                h0 = linear_extrap_to_zero(h1, s1, h2, s2)
                pair_results.append(
                    {
                        "pair": [s1, s2],
                        "cos": cos(h0, h_clear),
                        "l2": float(np.linalg.norm(h0 - h_clear)),
                    }
                )

            # direction alignment: does (h(s_low)-h(s_high)) align with (h_clear-h(s))?
            dir_checks = []
            for s_ref in [1, 3, 5]:
                h_ref = cache[(mm_idx, ctype, s_ref)]
                # use neighbor higher sev if possible
                s_hi = min(5, s_ref + 2)
                if s_hi == s_ref:
                    s_hi = s_ref - 2
                h_hi = cache[(mm_idx, ctype, s_hi)]
                # vector pointing toward lower severity
                v = h_ref - h_hi if s_ref < s_hi else h_hi - h_ref
                # standardize: v = h(lower) - h(higher)
                lo, hi = (s_ref, s_hi) if s_ref < s_hi else (s_hi, s_ref)
                v = cache[(mm_idx, ctype, lo)] - cache[(mm_idx, ctype, hi)]
                dir_checks.append(
                    {
                        "from_sev": int(s_ref),
                        "pair": [int(lo), int(hi)],
                        "cos_v_to_clear_minus_href": cos(v, h_clear - h_ref),
                    }
                )

            # best single sev as predictor of clear (oracle lower bound: just use mildest)
            best_sev = max(traj, key=lambda t: t["cos_clear"])

            rec = {
                "mmbench_index": mm_idx,
                "L2-category": ex["L2-category"],
                "corrupt_type": ctype,
                "traj": traj,
                "ls_fit": {
                    "cos": cos(h_ls, h_clear),
                    "l2": float(np.linalg.norm(h_ls - h_clear)),
                },
                "pair_extrap": pair_results,
                "dir_align": dir_checks,
                "best_observed_sev": best_sev,
                "cos_clear_to_self": 1.0,
                "norm_clear": float(np.linalg.norm(h_clear)),
            }
            all_records.append(rec)
            print(
                f"  {ctype:15s} cos@s1={traj[0]['cos_clear']:.3f} "
                f"@s5={traj[-1]['cos_clear']:.3f}  "
                f"LS_ĥ0={rec['ls_fit']['cos']:.3f}  "
                f"extrap(1,5)={next(p['cos'] for p in pair_results if p['pair']==[1,5]):.3f}  "
                f"dir_align@s3={dir_checks[1]['cos_v_to_clear_minus_href']:.3f}",
                flush=True,
            )

        # save per-example HS
        ex_dir = OUT / f"ex_{mm_idx}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        np.save(ex_dir / "h_clear.npy", h_clear)
        for ctype in CORRUPT_TYPES:
            stack = np.stack([cache[(mm_idx, ctype, s)] for s in SEVERITIES], 0)
            np.save(ex_dir / f"h_{ctype}_sev1to5.npy", stack)

    # ---- summaries ----
    def mean_key(path):
        vals = []
        for r in all_records:
            cur = r
            for p in path:
                cur = cur[p] if not isinstance(p, int) else cur[p]
            vals.append(cur)
        return float(np.nanmean(vals))

    summary = {
        "layer": LAYER,
        "repr": "mean image-token HS",
        "n": len(all_records),
        "mean_cos_by_sev": {
            str(s): float(
                np.nanmean(
                    [
                        next(t["cos_clear"] for t in r["traj"] if t["severity"] == s)
                        for r in all_records
                    ]
                )
            )
            for s in SEVERITIES
        },
        "mean_l2_by_sev": {
            str(s): float(
                np.nanmean(
                    [
                        next(t["l2_clear"] for t in r["traj"] if t["severity"] == s)
                        for r in all_records
                    ]
                )
            )
            for s in SEVERITIES
        },
        "ls_fit_ĥ0_mean_cos": float(np.nanmean([r["ls_fit"]["cos"] for r in all_records])),
        "ls_fit_ĥ0_mean_l2": float(np.nanmean([r["ls_fit"]["l2"] for r in all_records])),
        "pair_extrap_mean_cos": {
            f"{a}-{b}": float(
                np.nanmean(
                    [
                        next(p["cos"] for p in r["pair_extrap"] if p["pair"] == [a, b])
                        for r in all_records
                    ]
                )
            )
            for a, b in [(1, 3), (1, 5), (2, 4), (3, 5), (1, 2)]
        },
        "pair_extrap_mean_l2": {
            f"{a}-{b}": float(
                np.nanmean(
                    [
                        next(p["l2"] for p in r["pair_extrap"] if p["pair"] == [a, b])
                        for r in all_records
                    ]
                )
            )
            for a, b in [(1, 3), (1, 5), (2, 4), (3, 5), (1, 2)]
        },
        "mean_dir_align_at_s3": float(
            np.nanmean([r["dir_align"][1]["cos_v_to_clear_minus_href"] for r in all_records])
        ),
        "frac_ls_beats_sev1": float(
            np.mean(
                [
                    r["ls_fit"]["cos"]
                    > next(t["cos_clear"] for t in r["traj"] if t["severity"] == 1)
                    for r in all_records
                ]
            )
        ),
        "frac_extrap15_beats_sev1": float(
            np.mean(
                [
                    next(p["cos"] for p in r["pair_extrap"] if p["pair"] == [1, 5])
                    > next(t["cos_clear"] for t in r["traj"] if t["severity"] == 1)
                    for r in all_records
                ]
            )
        ),
        "by_corrupt": {},
    }
    for ctype in CORRUPT_TYPES:
        sub = [r for r in all_records if r["corrupt_type"] == ctype]
        summary["by_corrupt"][ctype] = {
            "cos_s1": float(
                np.mean([next(t["cos_clear"] for t in r["traj"] if t["severity"] == 1) for r in sub])
            ),
            "cos_s5": float(
                np.mean([next(t["cos_clear"] for t in r["traj"] if t["severity"] == 5) for r in sub])
            ),
            "ls_ĥ0": float(np.mean([r["ls_fit"]["cos"] for r in sub])),
            "extrap_1_5": float(
                np.mean(
                    [next(p["cos"] for p in r["pair_extrap"] if p["pair"] == [1, 5]) for r in sub]
                )
            ),
            "dir_align_s3": float(
                np.mean([r["dir_align"][1]["cos_v_to_clear_minus_href"] for r in sub])
            ),
        }

    (OUT / "records.json").write_text(
        json.dumps([{k: v for k, v in r.items()} for r in all_records], indent=2)
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sevs = SEVERITIES
    cos_m = [summary["mean_cos_by_sev"][str(s)] for s in sevs]
    l2_m = [summary["mean_l2_by_sev"][str(s)] for s in sevs]
    axes[0].plot(sevs, cos_m, "o-", color="#1f77b4", label="cos(h(s), h_clear)")
    axes[0].axhline(
        summary["ls_fit_ĥ0_mean_cos"],
        color="#2ca02c",
        ls="--",
        label=f"LS ĥ(0) cos={summary['ls_fit_ĥ0_mean_cos']:.3f}",
    )
    axes[0].axhline(
        summary["pair_extrap_mean_cos"]["1-5"],
        color="#d62728",
        ls=":",
        label=f"extrap(1,5) cos={summary['pair_extrap_mean_cos']['1-5']:.3f}",
    )
    axes[0].axhline(1.0, color="0.7", lw=0.8)
    axes[0].set_xlabel("severity")
    axes[0].set_ylabel("cosine vs h(clear)")
    axes[0].set_title("L16: severity trajectory vs clear")
    axes[0].legend(fontsize=8)
    axes[0].set_xticks(sevs)

    axes[1].plot(sevs, l2_m, "o-", color="#1f77b4", label="||h(s)-h_clear||")
    axes[1].axhline(
        summary["ls_fit_ĥ0_mean_l2"],
        color="#2ca02c",
        ls="--",
        label=f"LS ĥ(0) L2={summary['ls_fit_ĥ0_mean_l2']:.1f}",
    )
    axes[1].axhline(
        summary["pair_extrap_mean_l2"]["1-5"],
        color="#d62728",
        ls=":",
        label=f"extrap(1,5) L2={summary['pair_extrap_mean_l2']['1-5']:.1f}",
    )
    axes[1].set_xlabel("severity")
    axes[1].set_ylabel("L2 to h(clear)")
    axes[1].set_title("Distance to clear along severity")
    axes[1].legend(fontsize=8)
    axes[1].set_xticks(sevs)
    fig.tight_layout()
    fig.savefig(OUT / "severity_vs_clear.png", dpi=150)
    plt.close(fig)

    # bar: methods vs best observed
    methods = {
        "h(s=1)": summary["mean_cos_by_sev"]["1"],
        "h(s=3)": summary["mean_cos_by_sev"]["3"],
        "h(s=5)": summary["mean_cos_by_sev"]["5"],
        "LS ĥ(0)": summary["ls_fit_ĥ0_mean_cos"],
        "extrap(1,2)": summary["pair_extrap_mean_cos"]["1-2"],
        "extrap(1,5)": summary["pair_extrap_mean_cos"]["1-5"],
        "extrap(3,5)": summary["pair_extrap_mean_cos"]["3-5"],
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    names = list(methods.keys())
    vals = [methods[n] for n in names]
    colors = ["#4c78a8" if not n.startswith("extrap") and not n.startswith("LS") else "#f58518" for n in names]
    ax.bar(names, vals, color=colors)
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.set_ylim(0.9, 1.005)
    ax.set_ylabel("mean cos vs h(clear)")
    ax.set_title("Can severity extrapolation beat observed h(sev)?")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "method_compare_cos.png", dpi=150)
    plt.close(fig)

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
