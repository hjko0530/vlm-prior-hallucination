#!/usr/bin/env python3
"""Dump text→image focus (Σ_t a and Σ_t aV·v) for 3 example curated images.

Layers = mid→late recipe search layers (0-index = recipe-1).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dump_img_token_focus_from_text import tok_label, last_hs_per_layer  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    stable_seed,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import add_image_gaussian_noise  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DATASET = HERE / "datasets" / "mmbench_clear_ok_corrupt_fail"
OUT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_img_token_text_focus"
    / "examples_3"
)

# recipe layers from search → 0-index
RECIPE_LAYERS = [14, 16, 18, 20, 22, 24, 26, 27, 28]
SHOW_0IDX = [L - 1 for L in RECIPE_LAYERS]
SIGMA = 160.0

SAMPLE_IDS = [
    "2001004_original_grid_mask_s5",  # sheep
    "1000305_original_fog_s5",        # solutions
    "1697_swap_upsample_s5",          # tool / function
]


def load_samples():
    out = {}
    with (DATASET / "samples.jsonl").open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["sample_id"]] = r
    return out


def analyze_one(model, processor, sample, out_dir: Path):
    tokenizer = processor.tokenizer
    layers = model.model.language_model.layers
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_q = int(tcfg.num_attention_heads)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(tcfg.hidden_size) // n_q
    repeat = n_q // n_kv

    img = Image.open(DATASET / sample["corrupt_image"]).convert("RGB")
    prompt = sample["prompt"]
    inputs = build_chat_inputs(model, processor, prompt, img, answer=None)
    ids = inputs["input_ids"][0]
    img_idx = (ids == int(model.config.image_token_id)).nonzero(as_tuple=True)[0]
    after = (ids == int(model.config.vision_end_token_id)).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    labels = [tok_label(tokenizer, int(t)) for t in ids[text_idx]]

    grid = [int(x) for x in inputs["image_grid_thw"][0].tolist()]
    merge = int(model.config.vision_config.spatial_merge_size)
    th, tw = grid[1] // merge, grid[2] // merge
    n_img = int(img_idx.numel())
    n_text = len(labels)
    nL = len(layers)

    attns, vals = [], []

    def a_hook(mod, inp, out):
        attns.append(out[1].detach())

    def v_hook(mod, inp, out):
        vals.append(out.detach())

    handles = []
    for layer in layers:
        handles.append(layer.self_attn.register_forward_hook(a_hook))
        handles.append(layer.self_attn.v_proj.register_forward_hook(v_hook))
    with torch.no_grad():
        out_img = model(
            **inputs, use_cache=False, output_hidden_states=True, output_attentions=True
        )
    for h in handles:
        h.remove()
    hs_img = last_hs_per_layer(out_img)
    del out_img
    torch.cuda.empty_cache()

    noisy = add_image_gaussian_noise(
        img, SIGMA, stable_seed(0, "extraσ", sample["sample_id"], int(SIGMA))
    )
    inputs_n = build_chat_inputs(model, processor, prompt, noisy, answer=None)
    with torch.no_grad():
        out_n = model(**inputs_n, use_cache=False, output_hidden_states=True)
    hs_n = last_hs_per_layer(out_n)
    del out_n, inputs_n
    torch.cuda.empty_cache()

    attn_sum = np.zeros((nL, n_img), np.float32)
    score_sum = np.zeros((nL, n_img), np.float32)

    for L in range(nL):
        A = attns[L][0].float()
        A_ti = A[:, text_idx][:, :, img_idx]
        attn_sum[L] = A_ti.mean(0).sum(0).cpu().numpy()

        v_lin = vals[L][0].float()
        V = v_lin.view(-1, n_kv, head_dim)[img_idx]
        V = V.repeat_interleave(repeat, dim=1).permute(1, 0, 2).contiguous()
        v = (hs_img[L] - hs_n[L]).to(A.device)
        W = layers[L].self_attn.o_proj.weight.float()
        v_pre = torch.mv(W.T, v.to(W.device)).view(n_q, head_dim)
        score = torch.einsum("hti,hid,hd->ti", A_ti, V.to(A_ti.device), v_pre.to(A_ti.device))
        score_sum[L] = score.sum(0).detach().cpu().numpy()
        del A, A_ti, V, score

    del attns, vals

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "attn_sum_over_text.npy", attn_sum)
    np.save(out_dir / "score_sum_over_text.npy", score_sum)
    img.save(out_dir / "corrupt.png")

    tops = {}
    for L0 in SHOW_0IDX:
        order = np.argsort(-np.abs(score_sum[L0]))[:5]
        tops[f"recipe_L{L0+1}"] = [
            {
                "img_token": int(i),
                "row": int(i // tw),
                "col": int(i % tw),
                "score_sum": float(score_sum[L0, i]),
                "attn_sum": float(attn_sum[L0, i]),
            }
            for i in order
        ]

    meta = {
        "sample_id": sample["sample_id"],
        "mmbench_index": sample["mmbench_index"],
        "aug": sample["aug"],
        "severity": sample["severity"],
        "variant": sample["variant"],
        "gt_text": sample["gt_text"],
        "token_hw": [th, tw],
        "n_text": n_text,
        "n_img": n_img,
        "recipe_layers": RECIPE_LAYERS,
        "top_abs_score": tops,
        "prompt": prompt,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # per-sample spatial panel: rows = attn / score; cols = recipe layers
    img_np = np.asarray(img.convert("RGB"))
    ncols = len(SHOW_0IDX)
    fig, axes = plt.subplots(2, ncols, figsize=(ncols * 2.0, 4.6), squeeze=False)
    for c, L0 in enumerate(SHOW_0IDX):
        a_map = attn_sum[L0].reshape(th, tw)
        s_map = score_sum[L0].reshape(th, tw)
        ax0, ax1 = axes[0][c], axes[1][c]
        ax0.imshow(img_np, extent=(0, tw, th, 0), alpha=0.4)
        ax0.imshow(a_map, cmap="inferno", interpolation="nearest", alpha=0.8, extent=(0, tw, th, 0))
        ax0.set_title(f"L{L0+1}", fontsize=9)
        ax0.set_xticks([])
        ax0.set_yticks([])
        sl = np.percentile(np.abs(s_map), 99) + 1e-8
        ax1.imshow(img_np, extent=(0, tw, th, 0), alpha=0.4)
        ax1.imshow(
            s_map, cmap="RdBu_r", interpolation="nearest", vmin=-sl, vmax=sl, alpha=0.8, extent=(0, tw, th, 0)
        )
        ax1.set_xticks([])
        ax1.set_yticks([])
    axes[0][0].set_ylabel(r"$\sum_t a$", fontsize=10)
    axes[1][0].set_ylabel(r"$\sum_t aV\cdot v$", fontsize=10)
    fig.suptitle(
        f"{sample['sample_id']}  |  GT: {sample['gt_text']}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "spatial_by_search_layer.png", dpi=160)
    plt.close(fig)

    return {
        "sample_id": sample["sample_id"],
        "th": th,
        "tw": tw,
        "attn_sum": attn_sum,
        "score_sum": score_sum,
        "img_np": img_np,
        "gt_text": sample["gt_text"],
        "label": f"{sample['mmbench_index']} / {sample['aug']} s{sample['severity']}",
    }


def combined_figure(results, path: Path):
    """3 images × search layers for Σ_t aV·v only (cleaner comparison)."""
    nrows = len(results)
    ncols = len(SHOW_0IDX)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 2.2), squeeze=False)
    for r, res in enumerate(results):
        th, tw = res["th"], res["tw"]
        for c, L0 in enumerate(SHOW_0IDX):
            ax = axes[r][c]
            s_map = res["score_sum"][L0].reshape(th, tw)
            sl = np.percentile(np.abs(s_map), 99) + 1e-8
            ax.imshow(res["img_np"], extent=(0, tw, th, 0), alpha=0.4)
            ax.imshow(
                s_map,
                cmap="RdBu_r",
                interpolation="nearest",
                vmin=-sl,
                vmax=sl,
                alpha=0.8,
                extent=(0, tw, th, 0),
            )
            if r == 0:
                ax.set_title(f"L{L0+1}", fontsize=10)
            if c == 0:
                ax.set_ylabel(res["label"], fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        r"Where prompt text focuses ( $\sum_t aV\cdot v$ ) across mid→late layers",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )
    OUT.mkdir(parents=True, exist_ok=True)
    samples = load_samples()

    print("Loading model...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(DEFAULT_MODEL),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(DEFAULT_MODEL), trust_remote_code=False)
    model.eval()

    results = []
    for sid in SAMPLE_IDS:
        sample = samples[sid]
        print(f"\n=== {sid} ===", flush=True)
        res = analyze_one(model, processor, sample, OUT / sid)
        results.append(res)
        print(f"  saved {OUT / sid}", flush=True)

    combined_figure(results, OUT / "compare_3_images_score_sum.png")
    # also attn mass combined
    fig, axes = plt.subplots(len(results), len(SHOW_0IDX), figsize=(len(SHOW_0IDX) * 2.0, len(results) * 2.2), squeeze=False)
    for r, res in enumerate(results):
        th, tw = res["th"], res["tw"]
        for c, L0 in enumerate(SHOW_0IDX):
            ax = axes[r][c]
            a_map = res["attn_sum"][L0].reshape(th, tw)
            ax.imshow(res["img_np"], extent=(0, tw, th, 0), alpha=0.4)
            ax.imshow(a_map, cmap="inferno", interpolation="nearest", alpha=0.8, extent=(0, tw, th, 0))
            if r == 0:
                ax.set_title(f"L{L0+1}", fontsize=10)
            if c == 0:
                ax.set_ylabel(res["label"], fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(r"Where prompt text attends ( $\sum_t a_{t,i}$ ) across mid→late layers", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "compare_3_images_attn_sum.png", dpi=170)
    plt.close(fig)

    summary = {
        "samples": SAMPLE_IDS,
        "recipe_layers": RECIPE_LAYERS,
        "files": {
            "score_compare": "compare_3_images_score_sum.png",
            "attn_compare": "compare_3_images_attn_sum.png",
            "per_sample": {sid: f"{sid}/spatial_by_search_layer.png" for sid in SAMPLE_IDS},
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
