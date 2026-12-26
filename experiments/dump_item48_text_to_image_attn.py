#!/usr/bin/env python3
"""Dump Qwen2.5-VL-7B text→image attention for MMBench item 3001964 (clean)."""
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

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
)
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

PROMPT = """In nature, what's the relationship between these two creatures?
A. Competitive relationships
B. Parasitic relationships
C. Symbiotic relationship
D. Predatory relationships
Please select the correct answer from the options above. Respond with only the letter of the correct option. Do not explain. Answer:"""

OUT = HERE.parent / "outputs" / "qwen25_mmbench_item48_text2img_attn"
INDEX = 3001964
MAX_SIDE = 768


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


def main():
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading MMBench image...", flush=True)
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    row = next(r for r in ds if int(r["index"]) == INDEX)
    img = row["image"].convert("RGB")
    img = resize_max(img, MAX_SIDE)
    img.save(OUT / "image.png")
    print(f"image {img.size} cat={row['category']} answer={row['answer']}", flush=True)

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

    inputs = build_chat_inputs(model, processor, PROMPT, img, answer=None)
    ids = inputs["input_ids"][0]
    image_token_id = int(model.config.image_token_id)
    img_idx = (ids == image_token_id).nonzero(as_tuple=True)[0]
    n_img = int(img_idx.numel())
    if n_img == 0:
        raise SystemExit("no image tokens in input_ids")

    grid = inputs["image_grid_thw"][0].tolist()
    t, gh, gw = [int(x) for x in grid]
    merge = int(model.config.vision_config.spatial_merge_size)
    th, tw = gh // merge, gw // merge
    print(f"seq={ids.numel()} n_img={n_img} grid_thw=({t},{gh},{gw}) token_hw=({th},{tw})", flush=True)
    if t * th * tw != n_img:
        print("WARN token grid mismatch; falling back to 1D image axis", flush=True)
        th, tw = 1, n_img

    vis_end = int(model.config.vision_end_token_id)
    after = (ids == vis_end).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1 if after.numel() else int(img_idx[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    text_ids = ids[text_idx]
    labels = [tok_label(tokenizer, int(t)) for t in text_ids]
    print(f"text tokens {len(labels)} start={text_start}", flush=True)
    print("TEXT:", "".join(tokenizer.decode(list(map(int, text_ids)))), flush=True)

    captured: list[torch.Tensor | None] = []

    def hook(module, inputs, output):
        attn_weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if attn_weights is None:
            captured.append(None)
            return
        w = attn_weights[0]  # [H, Q, K]
        sl = w[:, text_idx][:, :, img_idx].mean(dim=0).detach().float().cpu()
        captured.append(sl)

    handles = []
    layers = model.model.language_model.layers
    for layer in layers:
        handles.append(layer.self_attn.register_forward_hook(hook))

    with torch.no_grad():
        out = model(**inputs, use_cache=False, output_attentions=True)

    for h in handles:
        h.remove()

    n_none = sum(1 for x in captured if x is None)
    print(f"captured {len(captured)} layers, none={n_none}", flush=True)
    if n_none == len(captured):
        raise SystemExit("attention weights were None; eager path failed")

    maps = torch.stack([x if x is not None else torch.zeros(len(labels), n_img) for x in captured])
    # [L, n_text, n_img]
    arr = maps.numpy()
    np.save(OUT / "text_to_image.npy", arr)
    mean_to_img = arr.sum(axis=2)  # total mass on image tokens per text token
    np.save(OUT / "mean_mass_to_image.npy", mean_to_img)

    meta = {
        "index": INDEX,
        "image_size": list(img.size),
        "n_layers": int(arr.shape[0]),
        "n_text": int(arr.shape[1]),
        "n_img": int(arr.shape[2]),
        "grid_thw": [t, gh, gw],
        "token_hw": [th, tw],
        "text_start": text_start,
        "labels": labels,
        "prompt": PROMPT,
        "model": str(DEFAULT_MODEL),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    (OUT / "overview.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "n_layers": int(arr.shape[0]),
                "mass": [[round(float(x), 5) for x in row] for row in mean_to_img],
            }
        )
    )

    # --- plots ---
    nL, nT, nI = arr.shape
    # 1) layer × text, attention mass on image
    fig, ax = plt.subplots(figsize=(max(10, nT * 0.18), 6.5))
    im = ax.imshow(mean_to_img, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_yticks(range(nL))
    ax.set_yticklabels([str(i) for i in range(nL)], fontsize=7)
    ax.set_xticks(range(nT))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("LLM layer")
    ax.set_xlabel("Text token")
    ax.set_title("Attention mass from each text token onto all image tokens")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="sum over image tokens")
    fig.tight_layout()
    fig.savefig(OUT / "layer_x_text_mass.png", dpi=160)
    plt.close(fig)

    # 2) all layers: text × image-token index
    cols = 4
    rows = int(np.ceil(nL / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.2), squeeze=False)
    vmax = np.percentile(arr, 99.5)
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        if i >= nL:
            ax.axis("off")
            continue
        ax.imshow(arr[i], aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"L{i}", fontsize=9)
        ax.set_xticks([])
        if i % cols == 0:
            ax.set_ylabel("text tok", fontsize=7)
        if i // cols == rows - 1:
            ax.set_xlabel("image tok", fontsize=7)
        step = max(1, nT // 12)
        ax.set_yticks(list(range(0, nT, step)))
        ax.set_yticklabels([labels[j] for j in range(0, nT, step)], fontsize=5)
    fig.suptitle("Each text token → every image token (head-mean attention)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "all_layers_text_x_image.png", dpi=140)
    plt.close(fig)

    # 3) spatial maps for option letters + last token, selected layers
    key_names = []
    key_idx = []
    joined = labels[:]
    # find first token of "A.", "B.", "C.", "D." after the question
    for letter, needle in [("A", "A"), ("B", "B"), ("C", "C"), ("D", "D")]:
        for i, lab in enumerate(labels):
            if lab == needle and i + 1 < len(labels) and labels[i + 1] in (".", "·."):
                # avoid matching A in "Answer"
                if i > 0:
                    key_names.append(letter)
                    key_idx.append(i)
                    break
    key_names.append("last")
    key_idx.append(nT - 1)

    spatial = arr.reshape(nL, nT, th, tw)
    show_layers = [0, 3, 7, 11, 15, 19, 23, 27]
    fig, axes = plt.subplots(
        len(key_names),
        len(show_layers),
        figsize=(len(show_layers) * 2.1, len(key_names) * 2.2),
        squeeze=False,
    )
    for r, (name, ti) in enumerate(zip(key_names, key_idx)):
        for c, L in enumerate(show_layers):
            ax = axes[r][c]
            m = spatial[L, ti]
            ax.imshow(m, cmap="magma", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"L{L}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{name}\n({labels[ti]})", fontsize=7)
    fig.suptitle("Spatial image attention (image tokens reshaped to grid)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "spatial_key_tokens.png", dpi=150)
    plt.close(fig)

    # last-token overlay on the photo for a few layers
    last = spatial[:, -1]  # [L, th, tw]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    img_np = np.asarray(img)
    for ax, L in zip(axes.ravel(), show_layers):
        heat = last[L]
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        heat_img = np.array(
            Image.fromarray((heat * 255).astype(np.uint8)).resize(img.size, Image.Resampling.BILINEAR)
        )
        ax.imshow(img_np)
        ax.imshow(heat_img, cmap="magma", alpha=0.55, vmin=0, vmax=255)
        ax.set_title(f"last token L{L}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Last-token attention over the image")
    fig.tight_layout()
    fig.savefig(OUT / "last_token_overlay.png", dpi=150)
    plt.close(fig)

    print("WROTE", OUT, flush=True)
    del out, model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
