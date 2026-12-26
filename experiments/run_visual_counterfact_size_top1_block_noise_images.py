#!/usr/bin/env python3
"""Apply baseline-LOO top-1 token block on high-noise WK & CF images.

For each strong-prior task:
  - Read top-1 query from no_img baseline LOO (by role)
  - On CF_σ320 and WK(original)_σ320 images:
      baseline (unpatched) vs block that role's query→option
        (option→out still open, same as baseline LOO trial)
  - Absolute full-vocab P(WK), P(CF)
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

from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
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

SRC = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
)
OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_top1_block_noise_images"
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
    return {
        "wk": wk,
        "cf": cf,
        "prior_margin": wk["prob"] - cf["prob"],
    }


def resolve_block_qi(tok, labels, option_span, top1: dict) -> tuple[int, str]:
    """Map no_img top1 to current (possibly image) sequence by role."""
    role = top1.get("role")
    token = top1.get("token")
    if role == "last" or (role is None and token == "\n"):
        return len(labels) - 1, "last"
    if role in CASCADE_ROLES or role in (
        "im_start", "last", "qmark", "im_end_user", "post_user_nl", "asst_role"
    ):
        try:
            roles = find_roles(labels, option_span)
        except Exception:
            roles = {}
        if roles.get(role) is not None:
            return int(roles[role]), role
    # left_context first im_start (asparagus case)
    if role == "left_context" and token == "<|im_start|>":
        for i, t in enumerate(labels):
            if t == "<|im_start|>":
                return i, "left_context_im_start"
    # fallback: match decoded token at end-ish
    if token is not None:
        for i in range(len(labels) - 1, -1, -1):
            if labels[i] == token and i not in set(option_span):
                return i, f"token_match:{token!r}"
    raise RuntimeError(f"cannot resolve block qi for top1={top1}")


def eval_image(model, processor, ex, prompt, image, option_span_ref, block_qi_resolver, top1):
    tok = processor.tokenizer
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing {missing}")
    all_q = {i for i in range(len(ids)) if i not in set(option_span)}
    qi, how = block_qi_resolver(tok, labels, option_span, top1)
    if qi in set(option_span):
        raise RuntimeError(f"block qi {qi} is inside option span")

    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    allow = all_q - {qi}
    blocked = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_token_reads_object(option_span, allow, block_object_reads_out=False),
    )
    return {
        "n_tokens": len(ids),
        "option_span": option_span,
        "block_qi": qi,
        "block_token": labels[qi],
        "block_resolve": how,
        "baseline": {
            "p_wk": base["wk"]["prob"],
            "p_cf": base["cf"]["prob"],
            "prior_margin": base["prior_margin"],
            "wk_form": base["wk"]["form"],
            "cf_form": base["cf"]["form"],
        },
        "top1_blocked": {
            "p_wk": blocked["wk"]["prob"],
            "p_cf": blocked["cf"]["prob"],
            "prior_margin": blocked["prior_margin"],
            "wk_form": blocked["wk"]["form"],
            "cf_form": blocked["cf"]["form"],
            "delta_p_wk": base["wk"]["prob"] - blocked["wk"]["prob"],
            "delta_margin": base["prior_margin"] - blocked["prior_margin"],
        },
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--src_dir", type=Path, default=SRC)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads((args.src_dir / "picked_tasks.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print(f"top1 block on WK/CF noise σ={args.noise_sigma}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    md = [
        f"# Top-1 baseline-LOO block on high-noise WK & CF (σ={args.noise_sigma})",
        "",
        "Block = same intervention as no_img baseline LOO top-1: that query cannot read option keys.",
        "",
        "| Task | top1 | img | base P(WK) | base P(CF) | block P(WK) | block P(CF) | ΔP(WK) | Δmargin |",
        "|------|------|-----|------------|------------|-------------|-------------|--------|---------|",
    ]

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        loo_path = args.src_dir / f"task_{ex['object']}.json"
        loo = json.loads(loo_path.read_text())
        top1 = loo["loo_ranked"][0]
        wk_first = default_wk_first(ex["row_idx"], args.seed)
        prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)

        wk0 = decode_image(ex["original_image"])
        cf0 = decode_image(ex["counterfact_image"])
        wk0, cf0 = resize_pair(wk0, cf0, args.max_side)
        seed_cf = stable_seed(ex["row_idx"], "top1_block", "cf", args.noise_sigma)
        seed_wk = stable_seed(ex["row_idx"], "top1_block", "wk", args.noise_sigma)
        img_cf = add_pixel_gauss(cf0, args.noise_sigma, seed_cf)
        img_wk = add_pixel_gauss(wk0, args.noise_sigma, seed_wk)

        print(
            f"\n######## {ex['object']} top1={top1['token']!r} ({top1['role']}) ########",
            flush=True,
        )
        rec = {
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "prompt": prompt,
            "no_img_top1": {
                "query_idx": top1["query_idx"],
                "token": top1["token"],
                "role": top1["role"],
                "delta_p_wk_no_img": top1["delta_p_wk"],
            },
        }
        for tag, img in (("WK_noise", img_wk), ("CF_noise", img_cf)):
            ev = eval_image(
                model, processor, ex, prompt, img, None, resolve_block_qi, top1
            )
            rec[tag] = ev
            b, k = ev["baseline"], ev["top1_blocked"]
            print(
                f"  {tag}: block qi={ev['block_qi']} {ev['block_token']!r} ({ev['block_resolve']})",
                flush=True,
            )
            print(
                f"    base  P(WK)={b['p_wk']:.4f} P(CF)={b['p_cf']:.3e} margin={b['prior_margin']:+.4f}",
                flush=True,
            )
            print(
                f"    block P(WK)={k['p_wk']:.4f} P(CF)={k['p_cf']:.3e} "
                f"ΔPwk={k['delta_p_wk']:+.4f} Δmargin={k['delta_margin']:+.4f}",
                flush=True,
            )
            md.append(
                f"| {ex['object']} | {top1['token']!r}/{top1['role']} | {tag} | "
                f"{b['p_wk']:.3f} | {b['p_cf']:.3e} | {k['p_wk']:.3f} | {k['p_cf']:.3e} | "
                f"{k['delta_p_wk']:+.3f} | {k['delta_margin']:+.3f} |"
            )

        rows.append(rec)
        safe = ex["object"].replace("'", "")
        (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
