#!/usr/bin/env python3
"""Per-example L16 t-SNE: corruption types × extra Gaussian scales.

For each of 5 MMBench reasoning examples (independent t-SNE):
  points = {clear} ∪ {corrupt_type @ sev3} ∪ {corrupt_type @ sev3 + Gauss(σ)}
  representation = mean image-token hidden state at recipe layer 16
  plot colored by corruption type; marker size / edge by extra-noise scale.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.manifold import TSNE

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

OUT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_L16_tsne_corrupt_plus_gauss"
)
SAMPLE_IDS_PATH = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_L16_probe"
    / "sample_ids.json"
)

LAYER = 16  # recipe layer → hidden_states[16]
CORRUPT_TYPES = [
    "frost",
    "fog",
    "grid_mask",
    "motion_blur",
    "brightness_up",
    "salt_pepper",
]
CORRUPT_SEV = 3
GAUSS_SCALES = [0, 80, 160, 240, 320]  # 0 = corrupt only / clear only
MAX_SIDE = 768
AUG_SEED = 42
N_EXAMPLES = 5


def add_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img, dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


@torch.no_grad()
def mean_img_token_hs(model, processor, image, prompt, layer: int) -> np.ndarray:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos = image_token_index(model, inputs)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[int(layer)][0, pos.to(out.hidden_states[int(layer)].device), :]
    vec = h.float().mean(0).detach().cpu().numpy()
    del out
    return np.ascontiguousarray(vec, dtype=np.float32)


def pick_five_examples(dataset, idxs: list[int]) -> list[dict]:
    """Diverse by L2-category from reason50 idxs."""
    from collections import defaultdict

    by_l2 = defaultdict(list)
    for di in idxs:
        row = dataset[int(di)]
        by_l2[str(row["L2-category"])].append((int(di), int(row["index"]), row))

    picks = []
    used = set()
    # one from each L2 category first
    for cat in sorted(by_l2.keys()):
        if len(picks) >= N_EXAMPLES:
            break
        di, mm_idx, row = by_l2[cat][0]
        picks.append(
            {
                "dataset_i": di,
                "mmbench_index": mm_idx,
                "category": row["category"],
                "L2-category": row["L2-category"],
                "row": row,
            }
        )
        used.add(di)
    # fill remaining from leftover idxs
    for di in idxs:
        if len(picks) >= N_EXAMPLES:
            break
        di = int(di)
        if di in used:
            continue
        row = dataset[di]
        picks.append(
            {
                "dataset_i": di,
                "mmbench_index": int(row["index"]),
                "category": row["category"],
                "L2-category": row["L2-category"],
                "row": row,
            }
        )
        used.add(di)
    return picks[:N_EXAMPLES]


def build_conditions(clean: Image.Image, mm_idx: int):
    """Yield (label_type, gauss_scale, image, meta)."""
    # clear + gauss scales
    for g in GAUSS_SCALES:
        img = add_gauss(clean, g, stable_seed(0, "tsne", mm_idx, "clear", g))
        yield "clear", g, img, {"aug": "none", "severity": 0}

    for ctype in CORRUPT_TYPES:
        params = vr_aug.get_aug_params(ctype, CORRUPT_SEV)
        augmenter = make_augmenter(ctype, params, AUG_SEED)
        corrupted = augmenter([clean], 0)[0]
        for g in GAUSS_SCALES:
            img = add_gauss(
                corrupted, g, stable_seed(0, "tsne", mm_idx, ctype, CORRUPT_SEV, g)
            )
            yield ctype, g, img, {"aug": ctype, "severity": CORRUPT_SEV}


def plot_one_tsne(coords, types, scales, title, path: Path):
    type_list = ["clear"] + CORRUPT_TYPES
    cmap = plt.get_cmap("tab10")
    color_of = {t: cmap(i) for i, t in enumerate(type_list)}

    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    types_arr = np.asarray(types)
    scales_arr = np.asarray(scales, dtype=int)

    # trajectory per corrupt type: σ=0 → … → max (shows scale relation)
    for t in type_list:
        mask = types_arr == t
        if not np.any(mask):
            continue
        idxs = np.where(mask)[0]
        order = idxs[np.argsort(scales_arr[idxs])]
        ax.plot(
            coords[order, 0],
            coords[order, 1],
            color=color_of[t],
            alpha=0.35,
            linewidth=1.2,
            zorder=1,
        )

    # markers: size ∝ extra Gauss; black edge = base corrupt (σ=0)
    order = np.argsort(scales_arr)[::-1]
    for i in order:
        t, g = types[i], scales[i]
        ms = 45 + 0.14 * float(g)
        ax.scatter(
            coords[i, 0],
            coords[i, 1],
            s=ms,
            c=[color_of[t]],
            alpha=0.9,
            edgecolors="k" if g == 0 else "0.35",
            linewidths=0.9 if g == 0 else 0.3,
            zorder=2 + (0 if g > 0 else 3),
        )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_of[t],
            markeredgecolor="k",
            markersize=8,
            label=t,
        )
        for t in type_list
    ]
    leg1 = ax.legend(handles=handles, title="corrupt type", loc="upper left", fontsize=8)
    ax.add_artist(leg1)

    size_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="0.5",
            markeredgecolor="k",
            markersize=max(4.0, np.sqrt(45 + 0.14 * g) / 2.2),
            label=f"+σ={g}" if g else "no extra σ",
        )
        for g in GAUSS_SCALES
    ]
    ax.legend(handles=size_handles, title="extra Gauss", loc="lower right", fontsize=8)

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        # GPU0 may be busy with reason50; prefer 1
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    OUT.mkdir(parents=True, exist_ok=True)
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    import yaml

    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    idxs = json.loads(SAMPLE_IDS_PATH.read_text())["idxs"]
    picks = pick_five_examples(dataset, idxs)
    print(
        "examples:",
        [(p["mmbench_index"], p["L2-category"]) for p in picks],
        flush=True,
    )

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    model.eval()

    manifest = {
        "layer": LAYER,
        "repr": "mean image-token HS at recipe L16",
        "corrupt_types": CORRUPT_TYPES,
        "corrupt_severity": CORRUPT_SEV,
        "gauss_scales": GAUSS_SCALES,
        "examples": [],
    }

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
        clean.save(ex_dir / "clear.png")

        vecs = []
        types = []
        scales = []
        records = []
        print(f"\n=== [{pi+1}/{N_EXAMPLES}] index={mm_idx} {pick['L2-category']} ===", flush=True)
        for ctype, g, img, meta in build_conditions(clean, mm_idx):
            v = mean_img_token_hs(model, processor, img, prompt, LAYER)
            vecs.append(v)
            types.append(ctype)
            scales.append(int(g))
            records.append(
                {
                    "corrupt_type": ctype,
                    "gauss_scale": int(g),
                    "aug": meta["aug"],
                    "severity": meta["severity"],
                    "norm": float(np.linalg.norm(v)),
                }
            )
            if len(records) % 10 == 0:
                print(f"  extracted {len(records)} points", flush=True)

        X = np.stack(vecs, 0)
        # independent t-SNE per example
        n = X.shape[0]
        perplexity = min(10, max(2, n // 4))
        coords = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=0,
            metric="cosine",
        ).fit_transform(X)

        for r, (x, y) in zip(records, coords):
            r["tsne_x"] = float(x)
            r["tsne_y"] = float(y)

        (ex_dir / "points.json").write_text(json.dumps(records, indent=2))
        np.save(ex_dir / "hs_mean_img_L16.npy", X)
        np.save(ex_dir / "tsne_coords.npy", coords)

        title = (
            f"L16 mean-imgTok t-SNE  |  MMBench {mm_idx}  ({pick['L2-category']})\n"
            f"color=corrupt type @ sev{CORRUPT_SEV}; size=extra Gauss σ"
        )
        plot_one_tsne(
            coords,
            types,
            scales,
            title,
            ex_dir / "tsne.png",
        )
        print(f"  saved {ex_dir / 'tsne.png'} n={n} perplexity={perplexity}", flush=True)

        manifest["examples"].append(
            {
                "mmbench_index": mm_idx,
                "dataset_i": pick["dataset_i"],
                "category": pick["category"],
                "L2-category": pick["L2-category"],
                "dir": str(ex_dir.relative_to(OUT)),
                "n_points": n,
                "question": row.get("question"),
            }
        )

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
