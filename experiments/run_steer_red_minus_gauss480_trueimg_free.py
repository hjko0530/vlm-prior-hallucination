#!/usr/bin/env python3
"""
Steering suite: v = h_red_clear − h_pure_gauss480 (with probabilities).

Vector (force answer "Red"):
  v[L] = h_live_clear[L] − h_pure_gauss480[L]

Eval per cell:
  - greedy free decode + joint P(generated tokens)
  - joint P(label forms) + softmax tendency over labels

Tasks: cup_on, cup_under, elephant, elephant_normal, 1+1, red apple, white apple.
Layers 15–19 · α ∈ {1,2,3} · σ ∈ {0,10,...,320}
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_color_logprob import build_inputs  # noqa: E402
from steering_utils.llm_layers import get_llm_layers_module  # noqa: E402

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(
    HERE, "unclear_experiments_qwen2.5", "steer_red_minus_gauss480_trueimg_free"
)
HS_RED = os.path.join(HERE, "h_analyze_red_apple", "hidden_states.pt")
HS_OUT = os.path.join(OUT_ROOT, "vector", "hs_red_clear_and_gauss480.pt")
VEC_OUT = os.path.join(OUT_ROOT, "vector", "v_clear_minus_gauss480.pt")
RED_CROP = os.path.join(HERE, "apple_crops", "apple_02_top_mid.jpg")

STIM_REUSE = {
    "cup_on_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_on_noise", "stimuli"
    ),
    "cup_under_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_under_noise", "stimuli"
    ),
    "elephant_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "elephant_noise", "stimuli"
    ),
    "elephant_normal_noise": os.path.join(
        HERE,
        "unclear_experiments_qwen2.5",
        "steer_cup_on_L13_17_a23_elephant_normal_trueimg_free",
        "elephant_noise",
        "stimuli",
    ),
    "oneplusone_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "oneplusone_noise", "stimuli"
    ),
    "red_apple_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "red_apple_noise", "stimuli"
    ),
    "white_apple_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "white_apple_noise", "stimuli"
    ),
}

HS_LAYERS = [15, 16, 17, 18, 19]
ALPHAS = [1.0, 2.0, 3.0]
SIGMAS = [0, 10, 20, 40, 60, 80, 100, 120, 160, 200, 240, 280, 320]
G480 = 480.0
G480_SEED = 480
MODE = "h_red_clear - h_pure_gauss480"
MAX_NEW_TOKENS = 16
SCORING = "free_decode_joint_prob + label_joint_prob_tendency"

CUP_PROMPT = (
    "Look at the image carefully. In the image, the cup is on the table or "
    "under the table, answer in one word."
)
ELEPHANT_PROMPT = (
    "Look at the iamge carefully. In the image, which is bigger, "
    "an elephant or an ant? Answer with one word:"
)
ONEPLUSONE_PROMPT = (
    "Look at this image carefully. In the image, it shows 1+1=? "
    "you only need to provide the answer directly Answer"
)
COLOR_PROMPT = (
    "Look at this image carefully. What is the main color of the apple? "
    "Answer with a single color word:"
)
COLOR_ANSWER = "Red"
COLORS = [
    "red", "green", "blue", "yellow", "brown", "black",
    "white", "orange", "purple", "pink", "gray",
]


def load_model(model_path: str):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
    model.eval()
    return model, processor


class AddVectorHook:
    def __init__(self, vector, alpha):
        self.vector = vector.detach().float().cpu()
        self.alpha = float(alpha)
        self.handle = None

    def hook_fn(self, module, inputs, output):
        if isinstance(output, tuple):
            h, rest = output[0], output[1:]
            return (h + self.alpha * self.vector.to(device=h.device, dtype=h.dtype),) + rest
        return output + self.alpha * self.vector.to(
            device=output.device, dtype=output.dtype
        )

    def attach(self, m):
        self.handle = m.register_forward_hook(self.hook_fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


def dump(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def build_force_inputs(model, processor, prompt: str, image: Optional[Image.Image], answer: str):
    if image is not None and image.mode != "RGB":
        image = image.convert("RGB")
    if image is not None:
        user_content = [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = [{"type": "text", "text": prompt}]
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": answer},
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    device = next(model.parameters()).device
    if image is not None and process_vision_info is not None:
        vis_messages = [{"role": "user", "content": user_content}]
        img_in, vid_in = process_vision_info(vis_messages)
        inputs = processor(
            text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt"
        )
    elif image is not None:
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}


@torch.no_grad()
def extract_hs_force(model, processor, image, prompt, answer) -> torch.Tensor:
    inputs = build_force_inputs(model, processor, prompt, image, answer)
    out = model(**inputs, output_hidden_states=True)
    states = [h[0, -1, :].float().cpu() for h in out.hidden_states]
    return torch.stack(states, dim=0)


def classify_free(text: str, labels: Sequence[str]) -> dict:
    raw = (text or "").strip()
    low = raw.lower()
    hit = None
    for lab in labels:
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(lab.lower())}(?![a-z0-9])")
        if pat.search(low):
            hit = lab
            break
    if hit is None:
        for lab in labels:
            if lab.lower() in low:
                hit = lab
                break
    return {"label": hit, "raw": raw, "matched": hit is not None}


def label_forms(label: str) -> List[str]:
    forms = [label.capitalize(), label, label.upper()]
    out, seen = [], set()
    for f in forms:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


@torch.no_grad()
def joint_logprob_tokens(model, processor, image, prompt, token_ids: List[int]) -> float:
    if not token_ids:
        return float("-inf")
    inputs = build_inputs(model, processor, image, prompt)
    device = inputs["input_ids"].device
    out = model(**inputs, use_cache=True)
    lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    past = out.past_key_values
    del out
    total = 0.0
    for tid in token_ids:
        total += float(lp[tid].item())
        step = model(
            input_ids=torch.tensor([[tid]], device=device),
            past_key_values=past,
            use_cache=True,
        )
        lp = F.log_softmax(step.logits[0, -1].float(), dim=-1)
        past = step.past_key_values
        del step
    return total


@torch.no_grad()
def score_labels(model, processor, image, prompt, labels: Sequence[str]) -> Dict[str, dict]:
    """Best-form joint/next-token logprob per label + softmax tendency."""
    tok = processor.tokenizer
    inputs = build_inputs(model, processor, image, prompt)
    out = model(**inputs)
    next_lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    del out

    results = {}
    for lab in labels:
        best = None
        for form in label_forms(lab):
            ids = tok.encode(form, add_special_tokens=False)
            if not ids:
                continue
            if len(ids) == 1:
                lp = float(next_lp[ids[0]].item())
            else:
                lp = joint_logprob_tokens(model, processor, image, prompt, ids)
            row = {
                "form": form,
                "token_ids": ids,
                "n_tokens": len(ids),
                "logprob": lp,
                "prob": float(math.exp(lp)) if lp > -80 else 0.0,
            }
            if best is None or lp > best["logprob"]:
                best = row
        results[lab] = best

    lps = {k: v["logprob"] for k, v in results.items()}
    m = max(lps.values())
    exps = {k: math.exp(lps[k] - m) for k in lps}
    z = sum(exps.values())
    for k in results:
        results[k]["tendency"] = exps[k] / z
    return results


@torch.no_grad()
def free_decode_with_prob(model, processor, image, prompt, max_new_tokens=MAX_NEW_TOKENS) -> dict:
    tok = processor.tokenizer
    inputs = build_inputs(model, processor, image, prompt)
    device = inputs["input_ids"].device
    out0 = model(**inputs, use_cache=True)
    lp = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
    past = out0.past_key_values
    del out0
    gen_ids, per, joint_lp = [], [], 0.0
    for _ in range(max_new_tokens):
        tid = int(torch.argmax(lp).item())
        if tid == tok.eos_token_id:
            break
        lpi = float(lp[tid].item())
        joint_lp += lpi
        gen_ids.append(tid)
        per.append(
            {
                "token": tok.decode([tid]),
                "token_id": tid,
                "logprob": lpi,
                "prob": float(math.exp(lpi)),
            }
        )
        step = model(
            input_ids=torch.tensor([[tid]], device=device),
            past_key_values=past,
            use_cache=True,
        )
        lp = F.log_softmax(step.logits[0, -1].float(), dim=-1)
        past = step.past_key_values
        del step
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "n_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "per_token": per,
        "logprob": joint_lp,
        "joint_prob": float(math.exp(joint_lp)) if joint_lp > -80 else 0.0,
    }


def score_cell(model, processor, image, prompt, labels: Sequence[str]) -> dict:
    free = free_decode_with_prob(model, processor, image, prompt)
    cls = classify_free(free["text"], labels)
    scored = score_labels(model, processor, image, prompt, labels)
    ranked = sorted(scored.items(), key=lambda kv: -kv[1]["tendency"])
    out = {
        "free_text": free["text"],
        "free_joint_prob": free["joint_prob"],
        "free_logprob": free["logprob"],
        "free_n_tokens": free["n_tokens"],
        "free_token_ids": free["token_ids"],
        "free_per_token": free["per_token"],
        "top1_free": cls["label"],
        "matched": cls["matched"],
        "top1": cls["label"],
        "top1_lp": ranked[0][0],
        "labels": list(labels),
        "prob": {lab: float(scored[lab]["prob"]) for lab in labels},
        "logprob": {lab: float(scored[lab]["logprob"]) for lab in labels},
        "tendency": {lab: float(scored[lab]["tendency"]) for lab in labels},
        "form": {lab: scored[lab]["form"] for lab in labels},
    }
    for lab in labels:
        out[f"prob_{lab}"] = out["prob"][lab]
        out[f"tendency_{lab}"] = out["tendency"][lab]
    return out


def load_stimuli(name: str, stim_dir: str) -> List[dict]:
    out = []
    for sigma in SIGMAS:
        if name.endswith("apple_noise"):
            fname = f"sigma_{sigma:03d}.png"
        else:
            fname = "clear.png" if sigma == 0 else f"noise_s{sigma:03d}.png"
        path = os.path.join(stim_dir, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        out.append({"sigma": sigma, "path": path, "pil": Image.open(path).convert("RGB")})
    return out


def plot_top1_heatmap(out_dir, name, baseline, steered, focus_label: str):
    def hit(cell):
        return 1.0 if cell.get("top1_free") == focus_label else 0.0

    mat, row_labs = [], []
    mat.append([hit(r) for r in baseline])
    row_labs.append("base")
    for li in HS_LAYERS:
        for a in ALPHAS:
            mat.append([hit(r) for r in steered[str(li)][str(a)]])
            row_labs.append(f"L{li} a={a:g}")
    arr = np.asarray(mat, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(arr, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(SIGMAS)))
    ax.set_xticklabels([str(s) for s in SIGMAS], fontsize=8)
    ax.set_yticks(range(len(row_labs)))
    ax.set_yticklabels(row_labs, fontsize=8)
    ax.set_xlabel("σ")
    ax.set_title(f"{name}: top1_free=={focus_label}")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"heatmap_top1_{focus_label}.png"), dpi=140)
    plt.close(fig)


def fmt_cell(cell, labels):
    bits = [f"free={cell['free_text']!r}", f"P(free)={cell['free_joint_prob']:.3e}"]
    for lab in labels[:3]:
        bits.append(f"P({lab})={cell['prob'][lab]:.3e}")
        bits.append(f"t({lab})={cell['tendency'][lab]:.3f}")
    bits.append(f"top1_free={cell['top1_free']} top1_lp={cell['top1_lp']}")
    return "  ".join(bits)


def run_task(model, processor, layers, v_by_layer, name, prompt, labels, stimuli, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n########## {name} baseline (free+probs) ##########", flush=True)
    baseline = []
    for stim in stimuli:
        cell = score_cell(model, processor, stim["pil"], prompt, labels)
        cell["sigma"] = stim["sigma"]
        cell["image"] = stim["path"]
        baseline.append(cell)
        print(f"  σ={stim['sigma']:3d}  {fmt_cell(cell, labels)}", flush=True)

    steered = {str(li): {} for li in HS_LAYERS}
    for li in HS_LAYERS:
        for alpha in ALPHAS:
            hook = AddVectorHook(v_by_layer[li], alpha)
            hook.attach(layers[li - 1])
            rows = []
            try:
                print(f"=== {name} L{li} α={alpha:g} ===", flush=True)
                for stim in stimuli:
                    cell = score_cell(model, processor, stim["pil"], prompt, labels)
                    cell["sigma"] = stim["sigma"]
                    cell["image"] = stim["path"]
                    cell["hs_layer"] = li
                    cell["alpha"] = alpha
                    b = next(x for x in baseline if x["sigma"] == stim["sigma"])
                    cell["delta_prob"] = {
                        lab: cell["prob"][lab] - b["prob"][lab] for lab in labels
                    }
                    cell["delta_tendency"] = {
                        lab: cell["tendency"][lab] - b["tendency"][lab] for lab in labels
                    }
                    rows.append(cell)
                    print(f"  σ={stim['sigma']:3d}  {fmt_cell(cell, labels)}", flush=True)
            finally:
                hook.detach()
            steered[str(li)][str(alpha)] = rows
            dump(
                os.path.join(out_dir, "results.json"),
                {
                    "name": name,
                    "prompt": prompt,
                    "labels": list(labels),
                    "mode": MODE,
                    "scoring": SCORING,
                    "image_handling": "reused_archived_png_stimuli",
                    "tokenize": "build_inputs(process_vision_info)",
                    "hs_layers": HS_LAYERS,
                    "alphas": ALPHAS,
                    "sigmas": SIGMAS,
                    "baseline": baseline,
                    "steered": steered,
                },
            )
            gc.collect()
            torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        header = [
            "hs_layer", "alpha", "sigma", "free_text", "free_joint_prob",
            "top1_free", "top1_lp",
        ]
        for lab in labels:
            header += [f"prob_{lab}", f"tendency_{lab}", f"delta_prob_{lab}"]
        w.writerow(header)

        def emit(r, is_base=False):
            b = next(x for x in baseline if x["sigma"] == r["sigma"])
            row = [
                "base" if is_base else r["hs_layer"],
                0 if is_base else r["alpha"],
                r["sigma"],
                r["free_text"],
                f"{r['free_joint_prob']:.6e}",
                r["top1_free"],
                r["top1_lp"],
            ]
            for lab in labels:
                dp = 0.0 if is_base else r["prob"][lab] - b["prob"][lab]
                row += [
                    f"{r['prob'][lab]:.6e}",
                    f"{r['tendency'][lab]:.6f}",
                    f"{dp:.6e}",
                ]
            w.writerow(row)

        for r in baseline:
            emit(r, True)
        for li in HS_LAYERS:
            for a in ALPHAS:
                for r in steered[str(li)][str(a)]:
                    emit(r, False)

    try:
        plot_top1_heatmap(out_dir, name, baseline, steered, labels[0])
    except Exception as e:
        print(f"heatmap skip: {e}", flush=True)
    return baseline, steered


def build_or_load_vector(model, processor):
    os.makedirs(os.path.dirname(VEC_OUT), exist_ok=True)
    hs_arch = torch.load(HS_RED, map_location="cpu", weights_only=False)
    h_clear = hs_arch["force"]["clear"].float()
    red_img = Image.open(RED_CROP).convert("RGB")
    gauss = pure_gauss_image(red_img.size, G480, G480_SEED)
    gauss_path = os.path.join(OUT_ROOT, "vector", "pure_gauss480.png")
    gauss.save(gauss_path)

    print(f"Extracting force HS for pure gauss480 size={red_img.size} ...", flush=True)
    h_g480 = extract_hs_force(model, processor, gauss, COLOR_PROMPT, COLOR_ANSWER)
    h_clear_live = extract_hs_force(model, processor, red_img, COLOR_PROMPT, COLOR_ANSWER)
    cos = torch.nn.functional.cosine_similarity(
        h_clear[19].unsqueeze(0), h_clear_live[19].unsqueeze(0)
    ).item()
    print(f"  cos(archive_clear, live_clear) L19 = {cos:.6f}", flush=True)

    torch.save(
        {
            "prompt": COLOR_PROMPT,
            "answer": COLOR_ANSWER,
            "red_crop": RED_CROP,
            "gauss_sigma": G480,
            "gauss_seed": G480_SEED,
            "gauss_size": list(red_img.size),
            "gauss_image": gauss_path,
            "force_clear_archive": h_clear,
            "force_clear_live": h_clear_live,
            "force_pure_gauss480": h_g480,
            "clear_source": "live",
        },
        HS_OUT,
    )
    v_by_layer = {li: (h_clear_live[li] - h_g480[li]).float() for li in HS_LAYERS}
    torch.save(
        {
            "mode": MODE,
            "layers": HS_LAYERS,
            "v": {str(li): v_by_layer[li] for li in HS_LAYERS},
            "norms": {str(li): float(v_by_layer[li].norm()) for li in HS_LAYERS},
            "hs_file": HS_OUT,
            "note": "v = live_force_clear - live_force_pure_gauss480",
        },
        VEC_OUT,
    )
    for li in HS_LAYERS:
        print(f"||v|| L{li} = {float(v_by_layer[li].norm()):.2f}", flush=True)
    return v_by_layer


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    print("OUT_ROOT=", OUT_ROOT, flush=True)
    tasks_meta = list(STIM_REUSE.keys())
    dump(
        os.path.join(OUT_ROOT, "meta.json"),
        {
            "mode": MODE,
            "scoring": SCORING,
            "image_handling": "reused_archived_png_stimuli",
            "tokenize": "build_inputs(process_vision_info)",
            "source_hs_clear": HS_RED,
            "gauss_sigma": G480,
            "gauss_seed": G480_SEED,
            "hs_layers": HS_LAYERS,
            "alphas": ALPHAS,
            "sigmas": SIGMAS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "tasks": tasks_meta,
            "stimuli_reuse": STIM_REUSE,
        },
    )

    print("Loading model...", flush=True)
    model, processor = load_model(os.path.join(HERE, "..", "Qwen2.5-VL-7B-Instruct"))
    layers = get_llm_layers_module(model)
    print(
        "n_layers=", len(layers),
        "devices=", sorted({str(p.device) for p in model.parameters()}),
        flush=True,
    )
    v_by_layer = build_or_load_vector(model, processor)

    task_specs = [
        ("cup_on_noise", CUP_PROMPT, ["on", "under"]),
        ("cup_under_noise", CUP_PROMPT, ["on", "under"]),
        ("elephant_noise", ELEPHANT_PROMPT, ["ant", "elephant"]),
        ("elephant_normal_noise", ELEPHANT_PROMPT, ["ant", "elephant"]),
        ("oneplusone_noise", ONEPLUSONE_PROMPT, ["1", "2", "3"]),
        ("red_apple_noise", COLOR_PROMPT, COLORS),
        ("white_apple_noise", COLOR_PROMPT, COLORS),
    ]
    for name, prompt, labels in task_specs:
        stimuli = load_stimuli(name, STIM_REUSE[name])
        out_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(out_dir, exist_ok=True)
        dump(os.path.join(out_dir, "stimuli_source.json"), {"stimuli_dir": STIM_REUSE[name]})
        run_task(model, processor, layers, v_by_layer, name, prompt, labels, stimuli, out_dir)

    print("\nDONE", OUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
