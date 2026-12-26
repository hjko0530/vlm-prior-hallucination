#!/usr/bin/env python3
"""Text→image attention-weighted values dotted with steering v.

For each LLM layer:
  v = h(clean)[-1] − h(clean+σ)[-1]   (same recipe as noisy_m_noisyσ)
  score[t, i] = o_proj( sum_h a_{h,t,i} V_{h,i} ) · v
              = einsum('hti,hid,hd->ti', A, V, (W_O^T v) reshaped)

This is the residual-stream image contribution along the steering direction,
not raw attention mass.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, build_chat_inputs, stable_seed  # noqa: E402
from run_vlm_robustbench_reason50_top3_allsev_allaugs import add_image_gaussian_noise  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = """In nature, what's the relationship between these two creatures?
A. Competitive relationships
B. Parasitic relationships
C. Symbiotic relationship
D. Predatory relationships
Please select the correct answer from the options above. Respond with only the letter of the correct option. Do not explain. Answer:"""

OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_mmbench_item48_text2img_attn")
)
INDEX = 3001964
MAX_SIDE = 768
SIGMA = 160.0
SEED = 0


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def tok_label(tokenizer, tid: int) -> str:
    s = tokenizer.decode([int(tid)], skip_special_tokens=False)
    s = s.replace("\n", "↵").replace(" ", "·")
    if s.startswith("Ġ"):
        s = "·" + s[1:]
    return s if s else "?"


def last_hs(out) -> list[torch.Tensor]:
    # hidden_states[0]=embed, [1]=after layer 0, ...
    return [h[0, -1].detach().float().cpu() for h in out.hidden_states[1:]]


def main():
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    OUT.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    row = next(r for r in ds if int(r["index"]) == INDEX)
    img = resize_max(row["image"].convert("RGB"), MAX_SIDE)
    noisy = add_image_gaussian_noise(
        img, SIGMA, stable_seed(SEED, "extraσ", INDEX, "none", 0, int(SIGMA))
    )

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
    tokenizer = processor.tokenizer
    layers = model.model.language_model.layers
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_q = int(tcfg.num_attention_heads)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(tcfg.hidden_size) // n_q
    repeat = n_q // n_kv

    inputs = build_chat_inputs(model, processor, PROMPT, img, answer=None)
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
    print(f"n_text={n_text} n_img={n_img} token_hw=({th},{tw}) n_q={n_q} n_kv={n_kv}", flush=True)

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
        out_c = model(**inputs, use_cache=False, output_hidden_states=True, output_attentions=True)
    for h in handles:
        h.remove()
    hs_c = last_hs(out_c)
    del out_c
    torch.cuda.empty_cache()

    inputs_n = build_chat_inputs(model, processor, PROMPT, noisy, answer=None)
    with torch.no_grad():
        out_n = model(**inputs_n, use_cache=False, output_hidden_states=True)
    hs_n = last_hs(out_n)
    del out_n, inputs_n
    torch.cuda.empty_cache()

    nL = len(layers)
    attn_mass = np.zeros((nL, n_text), np.float32)
    score_mass = np.zeros((nL, n_text), np.float32)  # sum_i score[t,i]
    score_maps = np.zeros((nL, n_text, n_img), np.float32)
    attn_maps = np.zeros((nL, n_text, n_img), np.float32)
    v_norm = []

    img_idx_cpu = img_idx.cpu()
    text_idx_cpu = text_idx.cpu()

    for L in range(nL):
        A = attns[L][0].float()  # [H, Q, K]
        A_ti = A[:, text_idx][:, :, img_idx]  # [H, T, I]
        attn_maps[L] = A_ti.mean(0).cpu().numpy()
        attn_mass[L] = attn_maps[L].sum(1)

        v_lin = vals[L][0].float()  # [seq, n_kv*d]
        V = v_lin.view(-1, n_kv, head_dim)[img_idx]  # [I, n_kv, d]
        V = V.repeat_interleave(repeat, dim=1).permute(1, 0, 2).contiguous()  # [H, I, d]

        v = (hs_c[L] - hs_n[L]).to(A.device)
        v_norm.append(float(v.norm()))
        W = layers[L].self_attn.o_proj.weight.float()  # [hidden, hidden]
        v_pre = torch.mv(W.T, v.to(W.device))  # [hidden] = [H*d]
        v_hd = v_pre.view(n_q, head_dim)

        # score[t,i] = sum_{h,d} A[h,t,i] V[h,i,d] v_pre[h,d]
        score = torch.einsum("hti,hid,hd->ti", A_ti, V.to(A_ti.device), v_hd.to(A_ti.device))
        score_maps[L] = score.detach().cpu().numpy()
        score_mass[L] = score_maps[L].sum(1)
        print(
            f"  L{L:02d} attn_mass_mean={attn_mass[L].mean():.4f} "
            f"score_mean={score_mass[L].mean():.4f} |v|={v_norm[-1]:.2f}",
            flush=True,
        )
        del A, A_ti, V, score

    del attns, vals
    np.save(OUT / "attn_mass.npy", attn_mass)
    np.save(OUT / "value_dot_v_mass.npy", score_mass)
    np.save(OUT / "value_dot_v_maps.npy", score_maps)
    np.save(OUT / "text_to_image.npy", attn_maps)
    (OUT / "value_dot_v_meta.json").write_text(
        json.dumps(
            {
                "index": INDEX,
                "sigma": SIGMA,
                "v": "h(clean)[-1] - h(clean+σ)[-1] per layer",
                "score": "o_proj(sum_h a_h,t,i V_h,i) · v  (no o_proj bias)",
                "labels": labels,
                "token_hw": [th, tw],
                "v_norm": v_norm,
            },
            indent=2,
        )
    )

    nL, nT, nI = score_maps.shape

    fig, axes = plt.subplots(2, 1, figsize=(max(10, nT * 0.18), 10), sharex=True)
    im0 = axes[0].imshow(attn_mass, aspect="auto", interpolation="nearest", cmap="viridis")
    axes[0].set_ylabel("layer")
    axes[0].set_title("Attention mass on image tokens  (sum_i a_{t,i})")
    fig.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01)
    lim = np.percentile(np.abs(score_mass), 99)
    im1 = axes[1].imshow(
        score_mass, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-lim, vmax=lim
    )
    axes[1].set_ylabel("layer")
    axes[1].set_title("Image value along steering v  (sum_i o_proj(a_{t,i} V_i) · v)")
    axes[1].set_xticks(range(nT))
    axes[1].set_xticklabels(labels, rotation=90, fontsize=6)
    axes[1].set_xlabel("Text token")
    fig.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01)
    for ax in axes:
        ax.set_yticks(range(nL))
        ax.set_yticklabels([str(i) for i in range(nL)], fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "attn_vs_value_dot_v_mass.png", dpi=160)
    plt.close(fig)

    cols, rows = 4, int(np.ceil(nL / 4))
    vmax = np.percentile(np.abs(score_maps), 99.5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.2), squeeze=False)
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        if i >= nL:
            ax.axis("off")
            continue
        ax.imshow(score_maps[i], aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"L{i}  aV·v", fontsize=9)
        ax.set_xticks([])
        step = max(1, nT // 12)
        ax.set_yticks(list(range(0, nT, step)))
        ax.set_yticklabels([labels[j] for j in range(0, nT, step)], fontsize=5)
    fig.suptitle("Each text token → every image token: attention-weighted V dotted with steering v")
    fig.tight_layout()
    fig.savefig(OUT / "all_layers_value_dot_v.png", dpi=140)
    plt.close(fig)

    key_names, key_idx = [], []
    for needle in list("ABCD"):
        for i, lab in enumerate(labels):
            if lab == needle and i + 1 < len(labels) and labels[i + 1] in (".", "·."):
                key_names.append(needle)
                key_idx.append(i)
                break
    key_names.append("last")
    key_idx.append(nT - 1)
    spatial = score_maps.reshape(nL, nT, th, tw)
    show_layers = [0, 3, 7, 11, 15, 19, 23, 27]
    fig, axes = plt.subplots(
        len(key_names), len(show_layers), figsize=(len(show_layers) * 2.1, len(key_names) * 2.2), squeeze=False
    )
    for r, (name, ti) in enumerate(zip(key_names, key_idx)):
        sl = np.percentile(np.abs(spatial[:, ti]), 99) + 1e-8
        for c, L in enumerate(show_layers):
            ax = axes[r][c]
            ax.imshow(spatial[L, ti], cmap="RdBu_r", interpolation="nearest", vmin=-sl, vmax=sl)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"L{L}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{name}\n({labels[ti]})", fontsize=7)
    fig.suptitle("Spatial aV·v (red = image value aligned with +v / anti-noise)")
    fig.tight_layout()
    fig.savefig(OUT / "spatial_value_dot_v.png", dpi=150)
    plt.close(fig)

    last = spatial[:, -1]
    img_np = np.asarray(img)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, L in zip(axes.ravel(), show_layers):
        heat = last[L]
        m = np.max(np.abs(heat)) + 1e-8
        heat01 = (heat / (2 * m) + 0.5)
        heat_img = np.array(
            Image.fromarray((np.clip(heat01, 0, 1) * 255).astype(np.uint8)).resize(
                img.size, Image.Resampling.BILINEAR
            )
        )
        ax.imshow(img_np)
        ax.imshow(heat_img, cmap="RdBu_r", alpha=0.55, vmin=0, vmax=255)
        ax.set_title(f"last aV·v L{L}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Last-token image contribution along steering v")
    fig.tight_layout()
    fig.savefig(OUT / "last_token_value_dot_v_overlay.png", dpi=150)
    plt.close(fig)

    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
