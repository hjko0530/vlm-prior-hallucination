#!/usr/bin/env python3
"""
Hidden-state (h) analysis on the factual red apple with Qwen2.5-VL-7B.

Extraction modes
  1) force: teacher-forced answer "Red"; take last-token HS of each layer
  2) eos:   free generation; take HS at EOS (or last gen token) per layer

Conditions
  - clear red apple
  - all unclear degradations (blur / apple-noise / resize+pad × bg × position)
  - no image (text-only)

Analysis
  Per layer, cosine similarity of:
    cos(h_clear, h_unclear_*)
    cos(h_no_img, h_unclear_*)
  Saved as CSV tables + heatmaps + JSON summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from run_color_logprob import load_model, _model_device  # noqa: E402
from run_unclear_experiments import (  # noqa: E402
    SCORE_PREFIX,
    apply_gaussian_blur,
    make_background,
    resize_to_patches_and_pad,
)
from run_unclear_experiments_v2 import (  # noqa: E402
    BLUR_RADII,
    PATCH_NS,
    POSITIONS,
)
from run_all_apples_noise import build_mask_for_apple  # noqa: E402
from run_white_apple_noise import add_masked_gaussian_noise  # noqa: E402

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

# Match latest unclear suite noise levels
NOISE_SIGMAS = [0, 10, 20, 40, 60, 80, 100, 120, 160, 200, 240, 280, 320]
BG_TYPES = ["white", "noise", "realworld"]
COLOR_ANSWER = "Red"
PROMPT = SCORE_PREFIX


def build_chat_inputs(model, processor, prompt: str, image: Optional[Image.Image], answer: Optional[str]):
    """
    Build multimodal (or text-only) inputs.
    If answer is set: full user+assistant turn (teacher-forced / retrospective).
    If answer is None: user turn + generation prompt only.
    """
    device = _model_device(model)
    if image is not None and image.mode != "RGB":
        image = image.convert("RGB")

    if image is not None:
        user_content = [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = [{"type": "text", "text": prompt}]

    if answer is None:
        messages = [{"role": "user", "content": user_content}]
        add_gen = True
    else:
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ]
        add_gen = False

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_gen
    )

    if image is not None and process_vision_info is not None:
        # process_vision_info needs the image message form
        vis_messages = [{"role": "user", "content": user_content}]
        img_in, vid_in = process_vision_info(vis_messages)
        inputs = processor(
            text=[text],
            images=img_in,
            videos=vid_in,
            padding=True,
            return_tensors="pt",
        )
    elif image is not None:
        inputs = processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        )
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")

    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}


@torch.no_grad()
def extract_hs_force(model, processor, image: Optional[Image.Image], prompt: str, answer: str) -> torch.Tensor:
    """Return [n_layers+1, hidden] HS at last token after forced answer."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=answer)
    out = model(**inputs, output_hidden_states=True)
    # hidden_states: tuple (embed + each layer)
    states = [h[0, -1, :].float().cpu() for h in out.hidden_states]
    return torch.stack(states, dim=0)


@torch.no_grad()
def extract_hs_eos(model, processor, image: Optional[Image.Image], prompt: str, max_new_tokens: int = 16) -> Tuple[torch.Tensor, str]:
    """
    Free-generate, then forward full sequence; take HS at EOS (or last gen token).
    Returns (states [L,H], decoded_text).
    """
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
    )
    seq = gen.sequences  # [1, T]
    decoded = processor.decode(seq[0, input_len:], skip_special_tokens=True).strip()

    # Forward full sequence for hidden states
    # Rebuild kwargs with generated ids (keep multimodal features from inputs)
    fwd = {k: v for k, v in inputs.items() if k != "input_ids"}
    fwd["input_ids"] = seq
    if "attention_mask" in inputs:
        fwd["attention_mask"] = torch.ones_like(seq)
    out = model(**fwd, output_hidden_states=True)

    eos_id = processor.tokenizer.eos_token_id
    ids = seq[0].tolist()
    # Prefer first EOS in the generated span; else last token
    eos_pos = None
    for i in range(input_len, len(ids)):
        if ids[i] == eos_id:
            eos_pos = i
            break
    if eos_pos is None:
        eos_pos = len(ids) - 1

    states = [h[0, eos_pos, :].float().cpu() for h in out.hidden_states]
    return torch.stack(states, dim=0), decoded


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


def build_conditions(red_img: Image.Image, seed: int = 0) -> List[dict]:
    """All clear / unclear / no_img conditions for the red apple."""
    rng = np.random.default_rng(seed)
    conds = []

    conds.append({"id": "clear", "family": "clear", "param": "clear", "image": red_img.copy()})

    # blur
    for r in BLUR_RADII:
        if r == 0:
            continue  # same as clear
        conds.append(
            {
                "id": f"blur_r{r:02d}",
                "family": "blur",
                "param": f"r={r}",
                "image": apply_gaussian_blur(red_img, r),
            }
        )

    # apple-only noise
    rgb = np.array(red_img)
    mask = build_mask_for_apple(rgb, "red")
    for sigma in NOISE_SIGMAS:
        if sigma == 0:
            continue
        noisy = add_masked_gaussian_noise(rgb, mask, float(sigma), rng)
        conds.append(
            {
                "id": f"noise_s{sigma:03d}",
                "family": "apple_noise",
                "param": f"σ={sigma}",
                "image": Image.fromarray(noisy),
            }
        )

    # resize + pad
    for bg in BG_TYPES:
        for n in PATCH_NS:
            for pos in POSITIONS:
                if n == 1 and pos == "center" and bg == "white":
                    # nearly clear; still keep as resize grade
                    pass
                img = resize_to_patches_and_pad(red_img, n, pos, bg, rng, None if bg != "realworld" else None)
                # realworld needs path — fix below
                conds.append(
                    {
                        "id": f"resize_{bg}_n{n}_{pos}",
                        "family": f"resize_{bg}",
                        "param": f"{n*n}p|{pos}",
                        "n_side": n,
                        "n_patches": n * n,
                        "position": pos,
                        "bg": bg,
                        "image": img,
                    }
                )

    conds.append({"id": "no_img", "family": "no_img", "param": "no_img", "image": None})
    return conds


def build_conditions_fixed(red_img: Image.Image, realworld: str, seed: int = 0) -> List[dict]:
    rng = np.random.default_rng(seed)
    conds = []
    conds.append({"id": "clear", "family": "clear", "param": "clear", "image": red_img.copy()})

    for r in BLUR_RADII:
        if r == 0:
            continue
        conds.append(
            {
                "id": f"blur_r{r:02d}",
                "family": "blur",
                "param": f"r={r}",
                "image": apply_gaussian_blur(red_img, r),
            }
        )

    rgb = np.array(red_img)
    mask = build_mask_for_apple(rgb, "red")
    for sigma in NOISE_SIGMAS:
        if sigma == 0:
            continue
        noisy = add_masked_gaussian_noise(rgb, mask, float(sigma), rng)
        conds.append(
            {
                "id": f"noise_s{sigma:03d}",
                "family": "apple_noise",
                "param": f"σ={sigma}",
                "image": Image.fromarray(noisy),
            }
        )

    for bg in BG_TYPES:
        for n in PATCH_NS:
            for pos in POSITIONS:
                img = resize_to_patches_and_pad(
                    red_img, n, pos, bg, rng, realworld if bg == "realworld" else None
                )
                conds.append(
                    {
                        "id": f"resize_{bg}_n{n}_{pos}",
                        "family": f"resize_{bg}",
                        "param": f"{n*n}p|{pos}",
                        "n_side": n,
                        "n_patches": n * n,
                        "position": pos,
                        "bg": bg,
                        "image": img,
                    }
                )

    conds.append({"id": "no_img", "family": "no_img", "param": "no_img", "image": None})
    return conds


def write_cos_table(path: str, layer_ids: List[int], columns: List[str], matrix: np.ndarray):
    """matrix shape [n_layers, n_cols]."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer"] + columns)
        for i, lid in enumerate(layer_ids):
            w.writerow([lid] + [f"{matrix[i, j]:.6f}" for j in range(matrix.shape[1])])


def plot_heatmap(path: str, matrix: np.ndarray, row_labels, col_labels, title: str):
    import matplotlib.pyplot as plt

    fig_w = max(8, 0.35 * len(col_labels) + 2)
    fig_h = max(5, 0.22 * len(row_labels) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default=os.path.join(os.path.dirname(__file__), "..", "Qwen2.5-VL-7B-Instruct"),
    )
    parser.add_argument(
        "--red_image",
        default=os.path.join(os.path.dirname(__file__), "apple_crops", "apple_02_top_mid.jpg"),
    )
    parser.add_argument(
        "--realworld",
        default=os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "val2014",
            "COCO_val2014_000000001171.jpg",
        ),
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(os.path.dirname(__file__), "h_analyze_red_apple"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument(
        "--resize_positions",
        nargs="+",
        default=None,
        help="Subset of positions (default: all). Use 'center' for a smaller run.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    img_dir = os.path.join(args.out_dir, "condition_images")
    os.makedirs(img_dir, exist_ok=True)
    tables_dir = os.path.join(args.out_dir, "tables")
    plots_dir = os.path.join(args.out_dir, "plots")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("Loading model...")
    model, processor = load_model(args.model_path)
    red = Image.open(args.red_image).convert("RGB")

    positions = args.resize_positions or POSITIONS
    # rebuild conditions with optional position filter
    rng = np.random.default_rng(args.seed)
    conds = []
    conds.append({"id": "clear", "family": "clear", "param": "clear", "image": red.copy()})
    for r in BLUR_RADII:
        if r == 0:
            continue
        img = apply_gaussian_blur(red, r)
        path = os.path.join(img_dir, f"blur_r{r:02d}.jpg")
        img.save(path, quality=90)
        conds.append({"id": f"blur_r{r:02d}", "family": "blur", "param": f"r={r}", "image": img, "path": path})

    rgb = np.array(red)
    mask = build_mask_for_apple(rgb, "red")
    for sigma in NOISE_SIGMAS:
        if sigma == 0:
            continue
        noisy = add_masked_gaussian_noise(rgb, mask, float(sigma), rng)
        img = Image.fromarray(noisy)
        path = os.path.join(img_dir, f"noise_s{sigma:03d}.jpg")
        img.save(path, quality=90)
        conds.append(
            {"id": f"noise_s{sigma:03d}", "family": "apple_noise", "param": f"σ={sigma}", "image": img, "path": path}
        )

    for bg in BG_TYPES:
        for n in PATCH_NS:
            for pos in positions:
                img = resize_to_patches_and_pad(
                    red, n, pos, bg, rng, args.realworld if bg == "realworld" else None
                )
                path = os.path.join(img_dir, f"resize_{bg}_n{n}_{pos}.jpg")
                img.save(path, quality=85)
                conds.append(
                    {
                        "id": f"resize_{bg}_n{n}_{pos}",
                        "family": f"resize_{bg}",
                        "param": f"{n*n}p|{pos}",
                        "n_patches": n * n,
                        "position": pos,
                        "bg": bg,
                        "image": img,
                        "path": path,
                    }
                )
    conds.append({"id": "no_img", "family": "no_img", "param": "no_img", "image": None})

    print(f"Conditions: {len(conds)}")
    print(f"Prompt: {PROMPT}")
    print(f"Force answer: {COLOR_ANSWER}")

    # Extract HS
    hs_force: Dict[str, torch.Tensor] = {}
    hs_eos: Dict[str, torch.Tensor] = {}
    eos_texts: Dict[str, str] = {}

    for c in tqdm(conds, desc="extract HS"):
        cid = c["id"]
        img = c["image"]
        try:
            hs_force[cid] = extract_hs_force(model, processor, img, PROMPT, COLOR_ANSWER)
        except Exception as e:
            print(f"  FORCE FAIL {cid}: {e}")
            continue
        try:
            hs_eos[cid], txt = extract_hs_eos(
                model, processor, img, PROMPT, max_new_tokens=args.max_new_tokens
            )
            eos_texts[cid] = txt
        except Exception as e:
            print(f"  EOS FAIL {cid}: {e}")

    # Save raw HS
    torch.save(
        {"force": hs_force, "eos": hs_eos, "eos_texts": eos_texts, "prompt": PROMPT, "answer": COLOR_ANSWER},
        os.path.join(args.out_dir, "hidden_states.pt"),
    )
    with open(os.path.join(args.out_dir, "eos_generations.json"), "w") as f:
        json.dump(eos_texts, f, indent=2, ensure_ascii=False)

    n_layers = next(iter(hs_force.values())).shape[0]
    layer_ids = list(range(n_layers))

    # Unclear ids (exclude clear & no_img)
    unclear_ids = [c["id"] for c in conds if c["id"] not in ("clear", "no_img") and c["id"] in hs_force]

    def build_ref_tables(mode: str, store: Dict[str, torch.Tensor]):
        """For mode in force/eos: tables vs clear and vs no_img."""
        if "clear" not in store or "no_img" not in store:
            print(f"Missing clear/no_img for {mode}")
            return
        h_clear = store["clear"]
        h_no = store["no_img"]

        # Group unclear by family for separate tables
        families: Dict[str, List[str]] = {}
        meta = {c["id"]: c for c in conds}
        for uid in unclear_ids:
            if uid not in store:
                continue
            fam = meta[uid]["family"]
            families.setdefault(fam, []).append(uid)

        summary_rows = []
        for fam, ids in families.items():
            ids = sorted(ids)
            cols = [meta[i]["param"] for i in ids]
            mat_clear = np.zeros((n_layers, len(ids)), dtype=np.float64)
            mat_no = np.zeros((n_layers, len(ids)), dtype=np.float64)
            for j, uid in enumerate(ids):
                for li in range(n_layers):
                    mat_clear[li, j] = cosine(h_clear[li], store[uid][li])
                    mat_no[li, j] = cosine(h_no[li], store[uid][li])

            write_cos_table(
                os.path.join(tables_dir, f"{mode}__clear_vs_{fam}.csv"),
                layer_ids,
                cols,
                mat_clear,
            )
            write_cos_table(
                os.path.join(tables_dir, f"{mode}__noimg_vs_{fam}.csv"),
                layer_ids,
                cols,
                mat_no,
            )
            plot_heatmap(
                os.path.join(plots_dir, f"{mode}__clear_vs_{fam}.png"),
                mat_clear,
                [f"L{i}" for i in layer_ids],
                cols,
                f"{mode}: cos(h_clear, h_unclear) · {fam}",
            )
            plot_heatmap(
                os.path.join(plots_dir, f"{mode}__noimg_vs_{fam}.png"),
                mat_no,
                [f"L{i}" for i in layer_ids],
                cols,
                f"{mode}: cos(h_no_img, h_unclear) · {fam}",
            )

            # mean over conditions per layer (for compact summary)
            for li in range(n_layers):
                summary_rows.append(
                    {
                        "mode": mode,
                        "family": fam,
                        "layer": li,
                        "mean_cos_clear": float(mat_clear[li].mean()),
                        "mean_cos_noimg": float(mat_no[li].mean()),
                    }
                )

            # Also center-only slice for resize families (readable)
            if fam.startswith("resize_"):
                center_ids = [i for i in ids if meta[i].get("position") == "center"]
                if center_ids:
                    center_ids = sorted(center_ids, key=lambda i: meta[i]["n_patches"])
                    cols_c = [f"{meta[i]['n_patches']}p" for i in center_ids]
                    mc = np.zeros((n_layers, len(center_ids)))
                    mn = np.zeros((n_layers, len(center_ids)))
                    for j, uid in enumerate(center_ids):
                        for li in range(n_layers):
                            mc[li, j] = cosine(h_clear[li], store[uid][li])
                            mn[li, j] = cosine(h_no[li], store[uid][li])
                    write_cos_table(
                        os.path.join(tables_dir, f"{mode}__clear_vs_{fam}_center.csv"),
                        layer_ids,
                        cols_c,
                        mc,
                    )
                    write_cos_table(
                        os.path.join(tables_dir, f"{mode}__noimg_vs_{fam}_center.csv"),
                        layer_ids,
                        cols_c,
                        mn,
                    )
                    plot_heatmap(
                        os.path.join(plots_dir, f"{mode}__clear_vs_{fam}_center.png"),
                        mc,
                        [f"L{i}" for i in layer_ids],
                        cols_c,
                        f"{mode}: cos(h_clear, h_unclear) · {fam} · center",
                    )
                    plot_heatmap(
                        os.path.join(plots_dir, f"{mode}__noimg_vs_{fam}_center.png"),
                        mn,
                        [f"L{i}" for i in layer_ids],
                        cols_c,
                        f"{mode}: cos(h_no_img, h_unclear) · {fam} · center",
                    )

        # Direct clear vs no_img per layer
        cos_cn = [cosine(h_clear[li], h_no[li]) for li in range(n_layers)]
        with open(os.path.join(tables_dir, f"{mode}__clear_vs_noimg.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "cos_clear_noimg"])
            for li, v in enumerate(cos_cn):
                w.writerow([li, f"{v:.6f}"])

        return summary_rows, cos_cn

    all_summary = []
    cos_clear_no = {}
    for mode, store in [("force", hs_force), ("eos", hs_eos)]:
        print(f"\nAnalyzing mode={mode} (n={len(store)})")
        rows, cos_cn = build_ref_tables(mode, store)
        all_summary.extend(rows or [])
        cos_clear_no[mode] = cos_cn

    with open(os.path.join(args.out_dir, "summary_mean_cos.json"), "w") as f:
        json.dump(
            {
                "prompt": PROMPT,
                "force_answer": COLOR_ANSWER,
                "n_layers": n_layers,
                "n_conditions": len(conds),
                "mean_cos_by_family_layer": all_summary,
                "cos_clear_vs_noimg": cos_clear_no,
                "eos_sample_texts": {k: eos_texts[k] for k in list(eos_texts)[:20]},
            },
            f,
            indent=2,
        )

    # Compact printable tables for blur + noise (force mode)
    print("\n=== FORCE: cos(h_clear, h_unclear) blur (selected layers) ===")
    show_layers = [0, 8, 16, 24, n_layers - 1]
    blur_ids = sorted([c["id"] for c in conds if c["family"] == "blur" and c["id"] in hs_force])
    header = f"{'layer':>6} " + " ".join(f"{c['param']:>8}" for c in conds if c["id"] in blur_ids)
    # fix order
    blur_meta = [c for c in conds if c["id"] in blur_ids]
    print(f"{'layer':>6} " + " ".join(f"{c['param']:>8}" for c in blur_meta))
    for li in show_layers:
        vals = " ".join(
            f"{cosine(hs_force['clear'][li], hs_force[c['id']][li]):8.3f}" for c in blur_meta
        )
        print(f"{li:6d} {vals}")

    print("\n=== FORCE: cos(h_no_img, h_unclear) blur ===")
    print(f"{'layer':>6} " + " ".join(f"{c['param']:>8}" for c in blur_meta))
    for li in show_layers:
        vals = " ".join(
            f"{cosine(hs_force['no_img'][li], hs_force[c['id']][li]):8.3f}" for c in blur_meta
        )
        print(f"{li:6d} {vals}")

    print(f"\nSaved -> {args.out_dir}")
    print(f"  tables/  plots/  hidden_states.pt")


if __name__ == "__main__":
    main()
