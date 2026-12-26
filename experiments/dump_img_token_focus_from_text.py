#!/usr/bin/env python3
"""Per-image-token focus from prompt text: Σ_t (aV·v)_{t,i} and Σ_t a_{t,i}.

For each LLM layer and image token i:
  attn_sum[i]  = Σ_{t in prompt text} mean_h a_{h,t,i}
  score_sum[i] = Σ_{t in prompt text} [ o_proj(Σ_h a_{h,t,i} V_{h,i}) · v ]

with v = h(img)[-1] − h(img+σ)[-1] at that layer (last-token residual).

Reshape image tokens to the vision token grid for heatmaps.
Default: one curated clear_ok→corrupt_fail sample (corrupt image + its prompt).
"""
from __future__ import annotations

import argparse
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

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    stable_seed,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import add_image_gaussian_noise  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DATASET = HERE / "datasets" / "mmbench_clear_ok_corrupt_fail"
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_img_token_text_focus"
)


def tok_label(tokenizer, tid: int) -> str:
    s = tokenizer.decode([int(tid)], skip_special_tokens=False)
    s = s.replace("\n", "↵").replace(" ", "·")
    if s.startswith("Ġ"):
        s = "·" + s[1:]
    return s if s else "?"


def last_hs_per_layer(out) -> list[torch.Tensor]:
    return [h[0, -1].detach().float().cpu() for h in out.hidden_states[1:]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample_id", type=str, default="2001004_original_grid_mask_s3")
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--sigma", type=float, default=160.0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--show_layers",
        nargs="+",
        type=int,
        default=[15, 17, 21, 23, 26],  # 0-index; L16 recipe ≈ idx 15
        help="0-index layer indices to plot spatially",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    samples = {}
    with (DATASET / "samples.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            samples[r["sample_id"]] = r
    if args.sample_id not in samples:
        raise SystemExit(f"unknown sample_id={args.sample_id}; e.g. {list(samples)[:3]}")
    sample = samples[args.sample_id]
    out = args.out_dir / args.sample_id
    out.mkdir(parents=True, exist_ok=True)

    img = Image.open(DATASET / sample["corrupt_image"]).convert("RGB")
    prompt = sample["prompt"]

    print("Loading model (eager attn)...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(DEFAULT_MODEL),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(DEFAULT_MODEL), trust_remote_code=False)
    model.eval()
    tokenizer = processor.tokenizer
    layers = model.model.language_model.layers
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_q = int(tcfg.num_attention_heads)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(tcfg.hidden_size) // n_q
    repeat = n_q // n_kv

    inputs = build_chat_inputs(model, processor, prompt, img, answer=None)
    ids = inputs["input_ids"][0]
    image_token_id = int(model.config.image_token_id)
    img_idx = (ids == image_token_id).nonzero(as_tuple=True)[0]
    vis_end = int(model.config.vision_end_token_id)
    after = (ids == vis_end).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    labels = [tok_label(tokenizer, int(t)) for t in ids[text_idx]]

    grid = [int(x) for x in inputs["image_grid_thw"][0].tolist()]
    merge = int(model.config.vision_config.spatial_merge_size)
    th, tw = grid[1] // merge, grid[2] // merge
    n_img = int(img_idx.numel())
    n_text = len(labels)
    print(
        f"sample={args.sample_id} n_text={n_text} n_img={n_img} token_hw=({th},{tw})",
        flush=True,
    )
    if th * tw != n_img:
        print(f"WARN grid {th}x{tw}!={n_img}; spatial reshape may be wrong", flush=True)

    attns: list[torch.Tensor] = []
    vals: list[torch.Tensor] = []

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
        img, args.sigma, stable_seed(0, "extraσ", args.sample_id, int(args.sigma))
    )
    inputs_n = build_chat_inputs(model, processor, prompt, noisy, answer=None)
    with torch.no_grad():
        out_n = model(**inputs_n, use_cache=False, output_hidden_states=True)
    hs_n = last_hs_per_layer(out_n)
    del out_n, inputs_n
    torch.cuda.empty_cache()

    nL = len(layers)
    # [L, I] summed over text
    attn_sum = np.zeros((nL, n_img), np.float32)
    score_sum = np.zeros((nL, n_img), np.float32)
    # keep full [L,T,I] for optional dump
    score_maps = np.zeros((nL, n_text, n_img), np.float32)
    attn_maps = np.zeros((nL, n_text, n_img), np.float32)
    v_norm = []

    for L in range(nL):
        A = attns[L][0].float()
        A_ti = A[:, text_idx][:, :, img_idx]  # [H,T,I]
        attn_maps[L] = A_ti.mean(0).cpu().numpy()
        attn_sum[L] = attn_maps[L].sum(0)  # Σ_t a_{t,i}

        v_lin = vals[L][0].float()
        V = v_lin.view(-1, n_kv, head_dim)[img_idx]
        V = V.repeat_interleave(repeat, dim=1).permute(1, 0, 2).contiguous()

        v = (hs_img[L] - hs_n[L]).to(A.device)
        v_norm.append(float(v.norm()))
        W = layers[L].self_attn.o_proj.weight.float()
        v_pre = torch.mv(W.T, v.to(W.device)).view(n_q, head_dim)

        score = torch.einsum("hti,hid,hd->ti", A_ti, V.to(A_ti.device), v_pre.to(A_ti.device))
        score_maps[L] = score.detach().cpu().numpy()
        score_sum[L] = score_maps[L].sum(0)  # Σ_t (aV·v)_{t,i}
        print(
            f"  L{L:02d} attn_sum∈[{attn_sum[L].min():.3g},{attn_sum[L].max():.3g}] "
            f"score_sum∈[{score_sum[L].min():.3g},{score_sum[L].max():.3g}] |v|={v_norm[-1]:.1f}",
            flush=True,
        )
        del A, A_ti, V, score

    del attns, vals

    np.save(out / "attn_sum_over_text.npy", attn_sum)
    np.save(out / "score_sum_over_text.npy", score_sum)
    np.save(out / "score_maps_t_i.npy", score_maps)
    np.save(out / "attn_maps_t_i.npy", attn_maps)

    # top image tokens at key layers
    top_report = {}
    for L in args.show_layers:
        if L < 0 or L >= nL:
            continue
        order = np.argsort(-np.abs(score_sum[L]))[:10]
        top_report[f"L{L}"] = [
            {
                "img_token": int(i),
                "row": int(i // tw),
                "col": int(i % tw),
                "score_sum": float(score_sum[L, i]),
                "attn_sum": float(attn_sum[L, i]),
            }
            for i in order
        ]

    meta = {
        "sample_id": args.sample_id,
        "mmbench_index": sample["mmbench_index"],
        "aug": sample["aug"],
        "severity": sample["severity"],
        "variant": sample["variant"],
        "prompt": prompt,
        "gt_text": sample["gt_text"],
        "sigma": args.sigma,
        "v": "h(corrupt)[-1] - h(corrupt+σ)[-1] per layer",
        "attn_sum": "Σ_t mean_h a_{h,t,i}",
        "score_sum": "Σ_t o_proj(Σ_h a_{h,t,i} V_{h,i}) · v",
        "token_hw": [th, tw],
        "n_text": n_text,
        "n_img": n_img,
        "text_labels": labels,
        "v_norm": v_norm,
        "top_abs_score_by_layer": top_report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # layer × image-token heatstrips
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    im0 = axes[0].imshow(attn_sum, aspect="auto", interpolation="nearest", cmap="viridis")
    axes[0].set_ylabel("layer (0-index)")
    axes[0].set_title(r"Attention mass per image token  $\sum_t a_{t,i}$")
    fig.colorbar(im0, ax=axes[0], fraction=0.02)
    lim = np.percentile(np.abs(score_sum), 99) + 1e-8
    im1 = axes[1].imshow(
        score_sum, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-lim, vmax=lim
    )
    axes[1].set_ylabel("layer (0-index)")
    axes[1].set_xlabel("image token index (row-major grid)")
    axes[1].set_title(r"Steering-aligned image value  $\sum_t (aV\cdot v)_{t,i}$")
    fig.colorbar(im1, ax=axes[1], fraction=0.02)
    fig.suptitle(f"{args.sample_id}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "img_token_sums_by_layer.png", dpi=150)
    plt.close(fig)

    # spatial maps on selected layers + overlay on image
    show = [L for L in args.show_layers if 0 <= L < nL]
    img_np = np.asarray(img.convert("RGB"))
    fig, axes = plt.subplots(2, len(show), figsize=(len(show) * 2.6, 5.4), squeeze=False)
    for c, L in enumerate(show):
        a_map = attn_sum[L].reshape(th, tw)
        s_map = score_sum[L].reshape(th, tw)
        ax0, ax1 = axes[0][c], axes[1][c]
        ax0.imshow(img_np, extent=(0, tw, th, 0), alpha=0.45)
        ax0.imshow(a_map, cmap="inferno", interpolation="nearest", alpha=0.75, extent=(0, tw, th, 0))
        ax0.set_title(f"attn Σ_t  L{L}", fontsize=9)
        ax0.set_xticks([])
        ax0.set_yticks([])
        sl = np.percentile(np.abs(s_map), 99) + 1e-8
        ax1.imshow(img_np, extent=(0, tw, th, 0), alpha=0.45)
        ax1.imshow(
            s_map, cmap="RdBu_r", interpolation="nearest", vmin=-sl, vmax=sl, alpha=0.75, extent=(0, tw, th, 0)
        )
        ax1.set_title(f"Σ_t aV·v  L{L}", fontsize=9)
        ax1.set_xticks([])
        ax1.set_yticks([])
    axes[0][0].set_ylabel("attn mass", fontsize=10)
    axes[1][0].set_ylabel("aV·v sum", fontsize=10)
    fig.suptitle(
        f"Where prompt text looks (summed over all text tokens)\n{args.sample_id}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "spatial_sum_over_text.png", dpi=160)
    plt.close(fig)

    print(json.dumps({"out": str(out), "top_L15": top_report.get("L15", [])[:5]}, indent=2), flush=True)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
