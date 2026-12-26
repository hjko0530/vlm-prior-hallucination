#!/usr/bin/env python3
"""
Rescore steer_red_trueimg_free / cup_on_noise with probabilities.

Vector: v = h_red_clear − h_red_no_img  (same as original suite)
Layers: 15–19 · α ∈ {1, 2, 3} · plus baseline

For each cell:
  - greedy free decode + joint P(generated tokens)
  - next-token P(On), P(Under) + softmax tendency
Uses archived PNG stimuli from the original free-decode run.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import sys
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_color_logprob import build_inputs, load_model  # noqa: E402
from steering_utils.llm_layers import get_llm_layers_module  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(
    HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_on_noise"
)
OUT = os.path.join(
    HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "with_probs", "cup_on_noise"
)
HS_RED = os.path.join(HERE, "h_analyze_red_apple", "hidden_states.pt")
HS_LAYERS = [15, 16, 17, 18, 19]
ALPHAS = [1.0, 2.0, 3.0]
SIGMAS = [0, 10, 20, 40, 60, 80, 100, 120, 160, 200, 240, 280, 320]
MODE = "h_red_clear - h_red_no_img"
MAX_NEW_TOKENS = 16
CUP_PROMPT = (
    "Look at the image carefully. In the image, the cup is on the table or "
    "under the table, answer in one word."
)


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


def classify_free(text: str, labels: Sequence[str]) -> dict:
    raw = (text or "").strip()
    low = raw.lower()
    hit = None
    for lab in labels:
        pat = re.compile(rf"(?<![a-z]){re.escape(lab.lower())}(?![a-z])")
        if pat.search(low):
            hit = lab
            break
    if hit is None:
        for lab in labels:
            if lab.lower() in low:
                hit = lab
                break
    return {"label": hit, "raw": raw, "matched": hit is not None}


@torch.no_grad()
def score_on_under(model, processor, image: Optional[Image.Image], prompt: str) -> Dict[str, dict]:
    """Next-token logprobs for On / Under (best single-token forms)."""
    tok = processor.tokenizer
    inputs = build_inputs(model, processor, image, prompt)
    out = model(**inputs)
    logprobs = F.log_softmax(out.logits[0, -1].float(), dim=-1)

    results = {}
    for label, forms in {
        "on": ["On", "on", "ON"],
        "under": ["Under", "under", "UNDER"],
    }.items():
        best = None
        for form in forms:
            ids = tok.encode(form, add_special_tokens=False)
            if len(ids) != 1:
                continue
            tid = ids[0]
            lp = float(logprobs[tid].item())
            row = {
                "form": form,
                "token_id": tid,
                "logprob": lp,
                "prob": math.exp(lp),
            }
            if best is None or lp > best["logprob"]:
                best = row
        results[label] = best

    lps = {k: v["logprob"] for k, v in results.items()}
    m = max(lps.values())
    exps = {k: math.exp(lps[k] - m) for k in lps}
    z = sum(exps.values())
    for k in results:
        results[k]["tendency"] = exps[k] / z
    return results


@torch.no_grad()
def free_decode_with_prob(model, processor, image, prompt, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy free decode + joint conditional P of generated continuation."""
    tok = processor.tokenizer
    inputs = build_inputs(model, processor, image, prompt)
    device = inputs["input_ids"].device

    out0 = model(**inputs, use_cache=True)
    lp = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
    past = out0.past_key_values
    del out0

    gen_ids = []
    per = []
    joint_lp = 0.0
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
    joint_prob = math.exp(joint_lp) if joint_lp > -80 else 0.0
    return {
        "text": text,
        "n_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "per_token": per,
        "logprob": joint_lp,
        "joint_prob": joint_prob,
    }


def score_cell(model, processor, image, prompt):
    free = free_decode_with_prob(model, processor, image, prompt)
    cls = classify_free(free["text"], ["on", "under"])
    ou = score_on_under(model, processor, image, prompt)
    return {
        "free_text": free["text"],
        "free_joint_prob": free["joint_prob"],
        "free_logprob": free["logprob"],
        "free_n_tokens": free["n_tokens"],
        "free_per_token": free["per_token"],
        "top1_free": cls["label"],
        "matched": cls["matched"],
        "prob_on": float(ou["on"]["prob"]),
        "prob_under": float(ou["under"]["prob"]),
        "logprob_on": float(ou["on"]["logprob"]),
        "logprob_under": float(ou["under"]["logprob"]),
        "tendency_on": float(ou["on"]["tendency"]),
        "tendency_under": float(ou["under"]["tendency"]),
        "form_on": ou["on"]["form"],
        "form_under": ou["under"]["form"],
        "top1_ou": "on"
        if ou["on"]["tendency"] >= ou["under"]["tendency"]
        else "under",
    }


def fmt_row(r):
    return (
        f"σ={r['sigma']:3d}  free={r['free_text']!r:12s}  "
        f"P(free)={r['free_joint_prob']:.3e}  "
        f"P(On)={r['prob_on']:.3e}  P(Under)={r['prob_under']:.3e}  "
        f"tend_on={r['tendency_on']:.3f} tend_under={r['tendency_under']:.3f}  "
        f"free_top1={r['top1_free']} ou_top1={r['top1_ou']}"
    )


def run_condition(model, processor, layers, v_by_layer, stimuli, prompt, li=None, alpha=None):
    hook = None
    if li is not None:
        hook = AddVectorHook(v_by_layer[li], alpha)
        hook.attach(layers[li - 1])
    rows = []
    try:
        for stim in stimuli:
            cell = score_cell(model, processor, stim["pil"], prompt)
            cell["sigma"] = stim["sigma"]
            cell["image"] = stim["path"]
            if li is not None:
                cell["hs_layer"] = li
                cell["alpha"] = alpha
            rows.append(cell)
            print("  " + fmt_row(cell), flush=True)
    finally:
        if hook is not None:
            hook.detach()
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "condition",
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
                "delta_tendency_on",
                "top1_free",
                "top1_ou",
            ]
        )
        base_by_sigma = {}
        steered_rows = []
        for r in rows:
            if "hs_layer" not in r:
                base_by_sigma[r["sigma"]] = r
            else:
                steered_rows.append(r)

        def emit(r, is_base=False):
            b = base_by_sigma[r["sigma"]]
            d_on = 0.0 if is_base else r["prob_on"] - b["prob_on"]
            d_under = 0.0 if is_base else r["prob_under"] - b["prob_under"]
            d_tend = 0.0 if is_base else r["tendency_on"] - b["tendency_on"]
            w.writerow(
                [
                    "cup_on_noise",
                    "base" if is_base else r["hs_layer"],
                    0 if is_base else r["alpha"],
                    r["sigma"],
                    r["free_text"],
                    f"{r['free_joint_prob']:.6e}",
                    f"{r['prob_on']:.6e}",
                    f"{r['prob_under']:.6e}",
                    f"{r['tendency_on']:.6f}",
                    f"{r['tendency_under']:.6f}",
                    f"{d_on:.6e}",
                    f"{d_under:.6e}",
                    f"{d_tend:.6f}",
                    r["top1_free"],
                    r["top1_ou"],
                ]
            )

        for r in sorted(base_by_sigma.values(), key=lambda x: x["sigma"]):
            emit(r, is_base=True)
        for r in steered_rows:
            emit(r, is_base=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    print("SRC=", SRC, flush=True)
    print("OUT=", OUT, flush=True)

    hs = torch.load(HS_RED, map_location="cpu", weights_only=False)
    v_by_layer = {
        li: hs["force"]["clear"][li].float() - hs["force"]["no_img"][li].float()
        for li in HS_LAYERS
    }
    for li in HS_LAYERS:
        print(f"||v|| L{li} = {float(v_by_layer[li].norm()):.2f}", flush=True)

    stimuli = []
    for sigma in SIGMAS:
        fname = "clear.png" if sigma == 0 else f"noise_s{sigma:03d}.png"
        path = os.path.join(SRC, "stimuli", fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        stimuli.append({"sigma": sigma, "path": path, "pil": Image.open(path).convert("RGB")})

    model, processor = load_model(os.path.join(HERE, "..", "Qwen2.5-VL-7B-Instruct"))
    layers = get_llm_layers_module(model)
    print("n_layers=", len(layers), "devices=", sorted({str(p.device) for p in model.parameters()}), flush=True)

    print("\n########## cup_on_noise baseline ##########", flush=True)
    baseline = run_condition(model, processor, layers, v_by_layer, stimuli, CUP_PROMPT)

    steered = {str(li): {} for li in HS_LAYERS}
    for li in HS_LAYERS:
        for a in ALPHAS:
            print(f"\n=== cup_on_noise L{li} α={a:g} ===", flush=True)
            steered[str(li)][str(a)] = run_condition(
                model, processor, layers, v_by_layer, stimuli, CUP_PROMPT, li=li, alpha=a
            )

    # attach deltas into steered rows for JSON
    base_by_sigma = {r["sigma"]: r for r in baseline}
    for li in HS_LAYERS:
        for a in ALPHAS:
            for r in steered[str(li)][str(a)]:
                b = base_by_sigma[r["sigma"]]
                r["delta_prob_on"] = r["prob_on"] - b["prob_on"]
                r["delta_prob_under"] = r["prob_under"] - b["prob_under"]
                r["delta_tendency_on"] = r["tendency_on"] - b["tendency_on"]
                r["delta_tendency_under"] = r["tendency_under"] - b["tendency_under"]

    payload = {
        "name": "cup_on_noise",
        "prompt": CUP_PROMPT,
        "mode": MODE,
        "scoring": "free_decode_joint_prob + next_token_on_under",
        "source_stimuli": os.path.join(SRC, "stimuli"),
        "source_hs": HS_RED,
        "hs_layers": HS_LAYERS,
        "alphas": ALPHAS,
        "sigmas": SIGMAS,
        "baseline": baseline,
        "steered": steered,
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    all_rows = list(baseline)
    for li in HS_LAYERS:
        for a in ALPHAS:
            all_rows.extend(steered[str(li)][str(a)])
    write_csv(os.path.join(OUT, "summary.csv"), all_rows)

    meta = {
        "mode": MODE,
        "scoring": "free_decode_joint_prob + next_token_on_under",
        "source_free_decode": SRC,
        "source_hs": HS_RED,
        "hs_layers": HS_LAYERS,
        "alphas": ALPHAS,
        "sigmas": SIGMAS,
        "task": "cup_on_noise",
    }
    with open(os.path.join(os.path.dirname(OUT), "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDONE", OUT, flush=True)


if __name__ == "__main__":
    main()
