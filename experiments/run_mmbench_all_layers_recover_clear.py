#!/usr/bin/env python3
"""Does v = h(corrupt) − h(corrupt+σ) recover h(clear) at layers other than L16?

Same 5 MMBench examples / 6 corrupt types / extra-Gauss σ as the L16 t-SNE dump.
One forward dumps *all* decoder layers for:
  - mean image-token HS
  - last-token HS (prefill last position; the L27 last-token site)

Then, per layer × site:
  cos(v, h_clear − h_corrupt)
  L2-optimal γ for h_c + γv ≈ h_clear
  L2-optimal γ for h_cn + γv ≈ h_clear  (≈1 means recover corrupt, not clear)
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
    stable_seed,
)
from run_vlm_robustbench_reason50_img_token_steer_swap import (  # noqa: E402
    image_token_index,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import resize_max  # noqa: E402
import aug as vr_aug  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402
from run_mmbench_L16_tsne_corrupt_plus_gauss import (  # noqa: E402
    AUG_SEED,
    CORRUPT_SEV,
    CORRUPT_TYPES,
    GAUSS_SCALES,
    MAX_SIDE,
    add_gauss,
)

OUT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_all_layers_recover_clear")
TSNE_MANIFEST = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_L16_tsne_corrupt_plus_gauss/manifest.json")
SAMPLE_IDS_PATH = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_L16_probe"
    / "sample_ids.json"
)
SITES = ("img_mean", "last")


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def l2opt_gamma(h_target: np.ndarray, h0: np.ndarray, v: np.ndarray) -> float:
    vv = float(np.dot(v, v))
    if vv < 1e-12:
        return 0.0
    return float(np.dot(h_target - h0, v) / vv)


@torch.no_grad()
def extract_all_layers(model, processor, image, prompt):
    """Return {site: [n_layers+1, d]} including hidden_states[0]=embed."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos = image_token_index(model, inputs)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    n_hs = len(out.hidden_states)
    img_rows = []
    last_rows = []
    for L in range(n_hs):
        h = out.hidden_states[L][0]
        img = h.index_select(0, pos.to(h.device)).float().mean(0)
        last = h[-1].float()
        img_rows.append(img.detach().cpu().numpy())
        last_rows.append(last.detach().cpu().numpy())
    del out
    return {
        "img_mean": np.stack(img_rows, 0).astype(np.float32),
        "last": np.stack(last_rows, 0).astype(np.float32),
        "n_hs": n_hs,
        "n_img": int(pos.numel()),
    }


def load_same_examples(dataset):
    man = json.loads(TSNE_MANIFEST.read_text())
    idxs = json.loads(SAMPLE_IDS_PATH.read_text())["idxs"]
    by_mm = {}
    for di in idxs:
        row = dataset[int(di)]
        by_mm[int(row["index"])] = (int(di), row)
    picks = []
    for ex in man["examples"]:
        mm = int(ex["mmbench_index"])
        di, row = by_mm[mm]
        picks.append(
            {
                "dataset_i": di,
                "mmbench_index": mm,
                "category": str(row["category"]),
                "L2-category": str(row["L2-category"]),
                "row": row,
            }
        )
    return picks


def conditions_for_recover(clean: Image.Image, mm_idx: int):
    """clear@σ=0 plus each corrupt type at every extra-Gauss scale."""
    yield "clear", 0, clean, {"aug": "none", "severity": 0}
    for ctype in CORRUPT_TYPES:
        params = vr_aug.get_aug_params(ctype, CORRUPT_SEV)
        augmenter = make_augmenter(ctype, params, AUG_SEED)
        corrupted = augmenter([clean], 0)[0]
        for g in GAUSS_SCALES:
            img = add_gauss(
                corrupted, g, stable_seed(0, "tsne", mm_idx, ctype, CORRUPT_SEV, g)
            )
            yield ctype, int(g), img, {"aug": ctype, "severity": CORRUPT_SEV}


def analyze_site(bank, n_layers: int, site: str) -> list[dict]:
    """bank[ex][key] = [n_layers+1, d] where key is (type, sigma)."""
    rows = []
    for L in range(1, n_layers + 1):
        recs = []
        for ex in bank:
            h_cl = ex[("clear", 0)][site][L]
            for ctype in CORRUPT_TYPES:
                h_c = ex[(ctype, 0)][site][L]
                for sigma in GAUSS_SCALES:
                    if sigma <= 0:
                        continue
                    h_cn = ex[(ctype, sigma)][site][L]
                    v = h_c - h_cn
                    g_from_c = l2opt_gamma(h_cl, h_c, v)
                    g_from_cn = l2opt_gamma(h_cl, h_cn, v)
                    h_hat_c = h_c + g_from_c * v
                    h_hat_cn = h_cn + g_from_cn * v
                    recs.append(
                        {
                            "mmbench_index": ex["mmbench_index"],
                            "corrupt_type": ctype,
                            "sigma": int(sigma),
                            "cos_c": cos(h_c, h_cl),
                            "cos_cn": cos(h_cn, h_cl),
                            "cos_v_dir": cos(v, h_cl - h_c),
                            "cos_v_to_clear_minus_noisy": cos(v, h_cl - h_cn),
                            "g_from_c": g_from_c,
                            "g_from_cn": g_from_cn,
                            "cos_hat_from_c": cos(h_hat_c, h_cl),
                            "cos_hat_from_cn": cos(h_hat_cn, h_cl),
                            "delta_cos_from_c": cos(h_hat_c, h_cl) - cos(h_c, h_cl),
                            "remain_frac": float(
                                np.linalg.norm(h_cl - h_hat_c)
                                / max(np.linalg.norm(h_cl - h_c), 1e-12)
                            ),
                        }
                    )
        rows.append(
            {
                "layer": L,
                "site": site,
                "n": len(recs),
                "mean_cos_c": float(np.nanmean([r["cos_c"] for r in recs])),
                "mean_cos_cn": float(np.nanmean([r["cos_cn"] for r in recs])),
                "mean_cos_v_dir": float(np.nanmean([r["cos_v_dir"] for r in recs])),
                "mean_cos_v_to_clear_minus_noisy": float(
                    np.nanmean([r["cos_v_to_clear_minus_noisy"] for r in recs])
                ),
                "mean_g_from_c": float(np.nanmean([r["g_from_c"] for r in recs])),
                "mean_g_from_cn": float(np.nanmean([r["g_from_cn"] for r in recs])),
                "mean_delta_cos": float(np.nanmean([r["delta_cos_from_c"] for r in recs])),
                "mean_remain_frac": float(np.nanmean([r["remain_frac"] for r in recs])),
                "frac_v_dir_gt_0.3": float(
                    np.mean([r["cos_v_dir"] > 0.3 for r in recs])
                ),
                "by_sigma": {
                    str(s): {
                        "cos_v_dir": float(
                            np.nanmean([r["cos_v_dir"] for r in recs if r["sigma"] == s])
                        ),
                        "g_from_c": float(
                            np.nanmean([r["g_from_c"] for r in recs if r["sigma"] == s])
                        ),
                        "g_from_cn": float(
                            np.nanmean([r["g_from_cn"] for r in recs if r["sigma"] == s])
                        ),
                        "delta_cos": float(
                            np.nanmean(
                                [r["delta_cos_from_c"] for r in recs if r["sigma"] == s]
                            )
                        ),
                    }
                    for s in GAUSS_SCALES
                    if s > 0
                },
            }
        )
    return rows


def plot_layer_curves(by_site: dict, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharex=True)
    colors = {"img_mean": "#1f77b4", "last": "#d62728"}
    labels = {"img_mean": "mean image tokens", "last": "last token"}

    def xs(rows):
        return [r["layer"] for r in rows]

    ax = axes[0, 0]
    for site, rows in by_site.items():
        ax.plot(xs(rows), [r["mean_cos_v_dir"] for r in rows], color=colors[site], lw=2, label=labels[site])
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_ylabel("cos(v, h_clear − h_corrupt)")
    ax.set_title("Is v aligned with corrupt→clear?")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.2, 1.02)

    ax = axes[0, 1]
    for site, rows in by_site.items():
        ax.plot(xs(rows), [r["mean_delta_cos"] for r in rows], color=colors[site], lw=2, label=labels[site])
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_ylabel("Δcos vs h_clear  (h_c + γ*v)")
    ax.set_title("Best-γ recovery gain from corrupt")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for site, rows in by_site.items():
        ax.plot(xs(rows), [r["mean_g_from_c"] for r in rows], color=colors[site], lw=2, label=labels[site] + " from corrupt")
        ax.plot(
            xs(rows),
            [r["mean_g_from_cn"] for r in rows],
            color=colors[site],
            lw=1.4,
            ls="--",
            label=labels[site] + " from noisy",
        )
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0, label="γ=1 recovers corrupt")
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_xlabel("layer (hidden_states[L] after layer L)")
    ax.set_ylabel("L2-optimal γ toward h_clear")
    ax.set_title("γ* to hit clear")
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(-0.5, 2.5)

    ax = axes[1, 1]
    for site, rows in by_site.items():
        ax.plot(xs(rows), [r["mean_remain_frac"] for r in rows], color=colors[site], lw=2, label=labels[site])
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.axvline(16, color="0.75", ls="--", lw=0.8)
    ax.axvline(27, color="0.75", ls=":", lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("||clear − ĥ|| / ||clear − corrupt||")
    ax.set_title("Residual after best-γ from corrupt")
    ax.legend(fontsize=8)
    ax.set_ylim(0.0, 1.05)

    fig.suptitle(
        "Recover h(clear) from v = h(corrupt)−h(corrupt+σ)\n"
        "5 MMBench × 6 augs × σ∈{80,160,240,320}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
        print(f"\n=== [{pi+1}/{len(picks)}] index={mm_idx} {pick['L2-category']} ===", flush=True)

        packed = {"mmbench_index": mm_idx, "L2-category": pick["L2-category"]}
        n_done = 0
        for ctype, g, img, _meta in conditions_for_recover(clean, mm_idx):
            hs = extract_all_layers(model, processor, img, prompt)
            if n_layers is None:
                n_layers = int(hs["n_hs"]) - 1
                print(f"  n_layers={n_layers} n_img={hs['n_img']}", flush=True)
            packed[(ctype, int(g))] = {
                "img_mean": hs["img_mean"],
                "last": hs["last"],
            }
            n_done += 1
            if n_done % 8 == 0:
                print(f"  extracted {n_done} conditions", flush=True)

        # persist compact npy: [n_cond, n_hs, d] plus keys
        keys = [("clear", 0)] + [(t, s) for t in CORRUPT_TYPES for s in GAUSS_SCALES]
        img_stack = np.stack([packed[k]["img_mean"] for k in keys], 0)
        last_stack = np.stack([packed[k]["last"] for k in keys], 0)
        np.save(ex_dir / "hs_img_mean_all_layers.npy", img_stack)
        np.save(ex_dir / "hs_last_all_layers.npy", last_stack)
        (ex_dir / "keys.json").write_text(
            json.dumps([{"corrupt_type": t, "sigma": s} for t, s in keys], indent=2)
        )
        bank.append(packed)
        print(f"  saved {ex_dir}", flush=True)

    by_site = {site: analyze_site(bank, n_layers, site) for site in SITES}
    slim = {
        site: [{k: v for k, v in r.items() if k != "by_sigma"} | {"by_sigma": r["by_sigma"]} for r in rows]
        for site, rows in by_site.items()
    }
    (OUT / "by_layer.json").write_text(json.dumps(slim, indent=2))

    # compact CSV
    lines = [
        "site,layer,cos_c,cos_cn,cos_v_dir,cos_v_clear_minus_noisy,"
        "g_from_c,g_from_cn,delta_cos,remain_frac,frac_v_dir_gt_0.3"
    ]
    for site, rows in by_site.items():
        for r in rows:
            lines.append(
                f"{site},{r['layer']},{r['mean_cos_c']:.6f},{r['mean_cos_cn']:.6f},"
                f"{r['mean_cos_v_dir']:.6f},{r['mean_cos_v_to_clear_minus_noisy']:.6f},"
                f"{r['mean_g_from_c']:.6f},{r['mean_g_from_cn']:.6f},"
                f"{r['mean_delta_cos']:.6f},{r['mean_remain_frac']:.6f},"
                f"{r['frac_v_dir_gt_0.3']:.4f}"
            )
    (OUT / "by_layer.csv").write_text("\n".join(lines) + "\n")

    plot_layer_curves(by_site, OUT / "recover_clear_by_layer.png")

    highlight = [8, 12, 16, 20, 24, 26, 27, 28]
    print("\n=== HIGHLIGHT (img_mean / last) ===", flush=True)
    for L in highlight:
        if L > n_layers:
            continue
        im = by_site["img_mean"][L - 1]
        lt = by_site["last"][L - 1]
        print(
            f"L{L:02d}  img  cos_v={im['mean_cos_v_dir']:+.3f}  Δcos={im['mean_delta_cos']:+.4f}  "
            f"γ_c={im['mean_g_from_c']:+.3f}  γ_cn={im['mean_g_from_cn']:+.3f}  remain={im['mean_remain_frac']:.3f}",
            flush=True,
        )
        print(
            f"     last  cos_v={lt['mean_cos_v_dir']:+.3f}  Δcos={lt['mean_delta_cos']:+.4f}  "
            f"γ_c={lt['mean_g_from_c']:+.3f}  γ_cn={lt['mean_g_from_cn']:+.3f}  remain={lt['mean_remain_frac']:.3f}",
            flush=True,
        )

    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
