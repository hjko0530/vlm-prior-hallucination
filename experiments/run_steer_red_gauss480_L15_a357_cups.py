#!/usr/bin/env python3
"""
L15 sweep α∈{3.5, 5, 7} for cup_on / cup_under using
v = h_red_clear − h_pure_gauss480 (reuse saved vector).

Records free-decode joint P + on/under probs/tendencies.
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

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_color_logprob import build_inputs  # noqa: E402
from steering_utils.llm_layers import get_llm_layers_module  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.join(
    HERE, "unclear_experiments_qwen2.5", "steer_red_minus_gauss480_trueimg_free"
)
OUT_ROOT = os.path.join(PARENT, "L15_a3.5_5_7_cups")
VEC_PATH = os.path.join(PARENT, "vector", "v_clear_minus_gauss480.pt")
STIM = {
    "cup_on_noise": os.path.join(PARENT, "cup_on_noise"),  # fallback paths below
    "cup_under_noise": os.path.join(PARENT, "cup_under_noise"),
}
# Prefer stimuli from original trueimg archive
STIM_SRC = {
    "cup_on_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_on_noise", "stimuli"
    ),
    "cup_under_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_under_noise", "stimuli"
    ),
}

HS_LAYER = 15
ALPHAS = [3.5, 5.0, 7.0]
SIGMAS = [0, 10, 20, 40, 60, 80, 100, 120, 160, 200, 240, 280, 320]
MODE = "h_red_clear - h_pure_gauss480"
MAX_NEW_TOKENS = 16
CUP_PROMPT = (
    "Look at the image carefully. In the image, the cup is on the table or "
    "under the table, answer in one word."
)
LABELS = ["on", "under"]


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
def score_labels(model, processor, image, prompt, labels: Sequence[str]) -> Dict[str, dict]:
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
            if len(ids) != 1:
                continue
            lp = float(next_lp[ids[0]].item())
            row = {
                "form": form,
                "token_ids": ids,
                "n_tokens": 1,
                "logprob": lp,
                "prob": float(math.exp(lp)),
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


def score_cell(model, processor, image, prompt, labels):
    free = free_decode_with_prob(model, processor, image, prompt)
    cls = classify_free(free["text"], labels)
    scored = score_labels(model, processor, image, prompt, labels)
    ranked = sorted(scored.items(), key=lambda kv: -kv[1]["tendency"])
    return {
        "free_text": free["text"],
        "free_joint_prob": free["joint_prob"],
        "free_logprob": free["logprob"],
        "free_n_tokens": free["n_tokens"],
        "free_token_ids": free["token_ids"],
        "free_per_token": free["per_token"],
        "top1_free": cls["label"],
        "matched": cls["matched"],
        "top1_lp": ranked[0][0],
        "labels": list(labels),
        "prob": {lab: float(scored[lab]["prob"]) for lab in labels},
        "logprob": {lab: float(scored[lab]["logprob"]) for lab in labels},
        "tendency": {lab: float(scored[lab]["tendency"]) for lab in labels},
        "form": {lab: scored[lab]["form"] for lab in labels},
        "prob_on": float(scored["on"]["prob"]),
        "prob_under": float(scored["under"]["prob"]),
        "tendency_on": float(scored["on"]["tendency"]),
        "tendency_under": float(scored["under"]["tendency"]),
    }


def load_stimuli(stim_dir: str) -> List[dict]:
    out = []
    for sigma in SIGMAS:
        fname = "clear.png" if sigma == 0 else f"noise_s{sigma:03d}.png"
        path = os.path.join(stim_dir, fname)
        out.append({"sigma": sigma, "path": path, "pil": Image.open(path).convert("RGB")})
    return out


def fmt(cell):
    return (
        f"free={cell['free_text']!r}  P(free)={cell['free_joint_prob']:.3e}  "
        f"P(on)={cell['prob_on']:.3e} t(on)={cell['tendency_on']:.3f}  "
        f"P(under)={cell['prob_under']:.3e} t(under)={cell['tendency_under']:.3f}  "
        f"top1_free={cell['top1_free']} top1_lp={cell['top1_lp']}"
    )


def run_task(model, processor, layers, v15, name, stimuli, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n########## {name} baseline ##########", flush=True)
    baseline = []
    for stim in stimuli:
        cell = score_cell(model, processor, stim["pil"], CUP_PROMPT, LABELS)
        cell["sigma"] = stim["sigma"]
        cell["image"] = stim["path"]
        baseline.append(cell)
        print(f"  σ={stim['sigma']:3d}  {fmt(cell)}", flush=True)

    steered = {str(HS_LAYER): {}}
    for alpha in ALPHAS:
        hook = AddVectorHook(v15, alpha)
        hook.attach(layers[HS_LAYER - 1])
        rows = []
        try:
            print(f"=== {name} L{HS_LAYER} α={alpha:g} ===", flush=True)
            for stim in stimuli:
                cell = score_cell(model, processor, stim["pil"], CUP_PROMPT, LABELS)
                cell["sigma"] = stim["sigma"]
                cell["image"] = stim["path"]
                cell["hs_layer"] = HS_LAYER
                cell["alpha"] = alpha
                b = next(x for x in baseline if x["sigma"] == stim["sigma"])
                cell["delta_prob_on"] = cell["prob_on"] - b["prob_on"]
                cell["delta_prob_under"] = cell["prob_under"] - b["prob_under"]
                cell["delta_tendency_on"] = cell["tendency_on"] - b["tendency_on"]
                rows.append(cell)
                print(f"  σ={stim['sigma']:3d}  {fmt(cell)}", flush=True)
        finally:
            hook.detach()
        steered[str(HS_LAYER)][str(alpha)] = rows
        dump(
            os.path.join(out_dir, "results.json"),
            {
                "name": name,
                "prompt": CUP_PROMPT,
                "labels": LABELS,
                "mode": MODE,
                "scoring": "free_decode_joint_prob + next_token_on_under",
                "hs_layers": [HS_LAYER],
                "alphas": ALPHAS,
                "sigmas": SIGMAS,
                "vector": VEC_PATH,
                "baseline": baseline,
                "steered": steered,
            },
        )
        gc.collect()
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "hs_layer",
                "alpha",
                "sigma",
                "free_text",
                "free_joint_prob",
                "prob_on",
                "prob_under",
                "tendency_on",
                "tendency_under",
                "delta_prob_on",
                "delta_prob_under",
                "top1_free",
                "top1_lp",
            ]
        )
        for r in baseline:
            w.writerow(
                [
                    "base",
                    0,
                    r["sigma"],
                    r["free_text"],
                    f"{r['free_joint_prob']:.6e}",
                    f"{r['prob_on']:.6e}",
                    f"{r['prob_under']:.6e}",
                    f"{r['tendency_on']:.6f}",
                    f"{r['tendency_under']:.6f}",
                    "0",
                    "0",
                    r["top1_free"],
                    r["top1_lp"],
                ]
            )
        for a in ALPHAS:
            for r in steered[str(HS_LAYER)][str(a)]:
                w.writerow(
                    [
                        HS_LAYER,
                        a,
                        r["sigma"],
                        r["free_text"],
                        f"{r['free_joint_prob']:.6e}",
                        f"{r['prob_on']:.6e}",
                        f"{r['prob_under']:.6e}",
                        f"{r['tendency_on']:.6f}",
                        f"{r['tendency_under']:.6f}",
                        f"{r['delta_prob_on']:.6e}",
                        f"{r['delta_prob_under']:.6e}",
                        r["top1_free"],
                        r["top1_lp"],
                    ]
                )


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    print("OUT_ROOT=", OUT_ROOT, flush=True)

    vec = torch.load(VEC_PATH, map_location="cpu", weights_only=False)
    v15 = vec["v"]["15"].float()
    print(f"||v|| L15 = {float(v15.norm()):.2f}", flush=True)

    dump(
        os.path.join(OUT_ROOT, "meta.json"),
        {
            "mode": MODE,
            "hs_layer": HS_LAYER,
            "alphas": ALPHAS,
            "sigmas": SIGMAS,
            "vector": VEC_PATH,
            "tasks": ["cup_on_noise", "cup_under_noise"],
            "scoring": "free_decode_joint_prob + next_token_on_under",
        },
    )

    model, processor = load_model(os.path.join(HERE, "..", "Qwen2.5-VL-7B-Instruct"))
    layers = get_llm_layers_module(model)
    print("devices=", sorted({str(p.device) for p in model.parameters()}), flush=True)

    for name in ["cup_on_noise", "cup_under_noise"]:
        stimuli = load_stimuli(STIM_SRC[name])
        run_task(
            model,
            processor,
            layers,
            v15,
            name,
            stimuli,
            os.path.join(OUT_ROOT, name),
        )

    print("\nDONE", OUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
