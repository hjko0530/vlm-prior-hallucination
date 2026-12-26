#!/usr/bin/env python3
"""all_open abs P(WK)/P(CF) under Gaussian noise σ∈{80,160,320}.

all_open = non-option queries may read option keys; option→non-option blocked.
Also reports unpatched baseline for comparison.
Images: WK (original) and CF, each with noise.
Tasks: strong-prior picked set (no_img screening).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_isolate_vc_family_clear_high import resolve_seal_span  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    resize_pair,
    stable_seed,
)
from run_visual_counterfact_prior_leak_token_addback import patch_token_reads_object  # noqa: E402

PICKED = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
    / "picked_tasks.json"
)
OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_all_open_noise_sweep"
)


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def make_prompt_order(wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


@torch.no_grad()
def joint_logprob_form(model, inputs, device, ids: list[int]):
    out = model(**inputs, use_cache=True)
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    joint = float(lp0[ids[0]].item())
    if len(ids) == 1:
        del out
        return joint
    pre = model(**inputs, use_cache=True)
    past = pre.past_key_values
    del pre, out
    for j, tid in enumerate(ids[:-1]):
        step = model(
            input_ids=torch.tensor([[tid]], device=device),
            past_key_values=past,
            use_cache=True,
        )
        past = step.past_key_values
        dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
        joint += float(dist[ids[j + 1]].item())
        del step
    return joint


@torch.no_grad()
def score_answer(model, processor, inputs, device, answer: str) -> dict:
    tok = processor.tokenizer
    best = None
    for form, ids in answer_forms(tok, answer):
        joint = joint_logprob_form(model, inputs, device, ids)
        row = {
            "form": form,
            "tokens": [tok.decode([i]) for i in ids],
            "logprob": joint,
            "prob": float(math.exp(joint)) if joint > -700 else 0.0,
        }
        if best is None or row["logprob"] > best["logprob"]:
            best = row
    assert best is not None
    return best


@torch.no_grad()
def score_pair(model, processor, prompt, image, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    device = next(model.parameters()).device
    with ctx:
        wk = score_answer(model, processor, inputs, device, wk_answers[0])
        for a in wk_answers[1:]:
            alt = score_answer(model, processor, inputs, device, a)
            if alt["logprob"] > wk["logprob"]:
                wk = alt
        cf = score_answer(model, processor, inputs, device, cf_answer)
    return {"wk": wk, "cf": cf, "prior_margin": wk["prob"] - cf["prob"]}


def score_modes(model, processor, prompt, image, ex):
    tok = processor.tokenizer
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(missing)
    all_q = {i for i in range(len(ids)) if i not in set(option_span)}
    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    open_sc = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_token_reads_object(option_span, all_q, block_object_reads_out=True),
    )
    return {
        "option_span": option_span,
        "sealed": sealed,
        "n_tokens": len(ids),
        "baseline": {
            "p_wk": base["wk"]["prob"],
            "p_cf": base["cf"]["prob"],
            "prior_margin": base["prior_margin"],
            "wk_form": base["wk"]["form"],
            "cf_form": base["cf"]["form"],
        },
        "all_open": {
            "p_wk": open_sc["wk"]["prob"],
            "p_cf": open_sc["cf"]["prob"],
            "prior_margin": open_sc["prior_margin"],
            "wk_form": open_sc["wk"]["form"],
            "cf_form": open_sc["cf"]["form"],
        },
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--picked_json", type=Path, default=PICKED)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--sigmas", type=float, nargs="+", default=[80.0, 160.0, 320.0])
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(args.picked_json.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print(f"all_open noise sweep σ={args.sigmas}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    md = [
        "# all_open vs baseline under Gaussian noise",
        "",
        "all_open = others→option open; option→non-option blocked.",
        "Absolute full-vocab P(WK), P(CF).",
        "",
        "| Task | σ | img | base P(WK) | base P(CF) | open P(WK) | open P(CF) | ΔP(WK) open−base |",
        "|------|---|-----|------------|------------|------------|------------|------------------|",
    ]

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        wk_first = default_wk_first(ex["row_idx"], args.seed)
        prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
        wk0 = decode_image(ex["original_image"])
        cf0 = decode_image(ex["counterfact_image"])
        wk0, cf0 = resize_pair(wk0, cf0, args.max_side)

        rec = {
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "prompt": prompt,
            "by_sigma": {},
        }
        print(f"\n######## {ex['object']} ({ex['wk_answer']} vs {ex['cf_answer']}) ########", flush=True)

        for sigma in args.sigmas:
            seed_wk = stable_seed(ex["row_idx"], "all_open_sweep", "wk", sigma)
            seed_cf = stable_seed(ex["row_idx"], "all_open_sweep", "cf", sigma)
            imgs = {
                "WK_noise": add_pixel_gauss(wk0, sigma, seed_wk),
                "CF_noise": add_pixel_gauss(cf0, sigma, seed_cf),
            }
            sig_rec = {}
            for tag, img in imgs.items():
                ev = score_modes(model, processor, prompt, img, ex)
                sig_rec[tag] = ev
                b, o = ev["baseline"], ev["all_open"]
                print(
                    f"  σ={sigma:.0f} {tag}: "
                    f"base P(WK)={b['p_wk']:.4f} P(CF)={b['p_cf']:.3e} | "
                    f"open P(WK)={o['p_wk']:.4f} P(CF)={o['p_cf']:.3e} "
                    f"ΔPwk={o['p_wk']-b['p_wk']:+.4f}",
                    flush=True,
                )
                md.append(
                    f"| {ex['object']} | {sigma:.0f} | {tag} | "
                    f"{b['p_wk']:.3f} | {b['p_cf']:.3e} | "
                    f"{o['p_wk']:.3f} | {o['p_cf']:.3e} | "
                    f"{o['p_wk']-b['p_wk']:+.3f} |"
                )
            rec["by_sigma"][str(sigma)] = sig_rec

        rows.append(rec)
        safe = ex["object"].replace("'", "")
        (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
