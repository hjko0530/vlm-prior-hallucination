#!/usr/bin/env python3
"""Add all_open (+ LOO from all_open) for the strong-prior size tasks.

all_open = non-option queries may read option keys; option→out blocked.
LOO: from all_open, block one query→option; rank by Δ prior_margin.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_easy_cumulative_layer_open import ALL_ROLES, find_roles  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
from run_visual_counterfact_isolate_vc_family_clear_high import resolve_seal_span  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
    stable_seed,
)
from run_visual_counterfact_prior_leak_token_addback import patch_token_reads_object  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
)


def make_prompt_order(wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


def token_role_label(qi: int, roles: dict, span: list[int]) -> str:
    for name in ALL_ROLES:
        if roles.get(name) == qi:
            return name
    if qi < min(span):
        return "left_context"
    if qi <= max(span):
        return "option_span"
    return "content_right"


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
            "n_tokens": len(ids),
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


def run_task(model, processor, ex, args, baseline_rec=None):
    tok = processor.tokenizer
    wk_first = default_wk_first(ex["row_idx"], args.seed)
    prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    image = None  # no_img
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(missing)
    try:
        roles = find_roles(labels, option_span)
    except Exception:
        roles = {r: None for r in CASCADE_ROLES}
    all_q = sorted(i for i in range(len(ids)) if i not in set(option_span))

    if baseline_rec is not None:
        base = {
            "p_wk": baseline_rec["baseline"]["p_wk"],
            "p_cf": baseline_rec["baseline"]["p_cf"],
            "prior_margin": baseline_rec["baseline"]["prior_margin"],
            "wk_form": baseline_rec["baseline"]["wk_form"],
            "cf_form": baseline_rec["baseline"]["cf_form"],
        }
        base_loo_top = baseline_rec.get("top10", [])[:8]
    else:
        sc = score_pair(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
        )
        base = {
            "p_wk": sc["wk"]["prob"],
            "p_cf": sc["cf"]["prob"],
            "prior_margin": sc["prior_margin"],
            "wk_form": sc["wk"],
            "cf_form": sc["cf"],
        }
        base_loo_top = []

    blind_sc = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_token_reads_object(option_span, set(), block_object_reads_out=True),
    )
    open_sc = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_token_reads_object(option_span, set(all_q), block_object_reads_out=True),
    )
    all_open = {
        "p_wk": open_sc["wk"]["prob"],
        "p_cf": open_sc["cf"]["prob"],
        "prior_margin": open_sc["prior_margin"],
        "wk_form": open_sc["wk"],
        "cf_form": open_sc["cf"],
    }
    blind = {
        "p_wk": blind_sc["wk"]["prob"],
        "p_cf": blind_sc["cf"]["prob"],
        "prior_margin": blind_sc["prior_margin"],
        "wk_form": blind_sc["wk"],
        "cf_form": blind_sc["cf"],
    }

    # LOO from all_open
    loo = []
    base_margin = all_open["prior_margin"]
    base_pwk = all_open["p_wk"]
    for qi in all_q:
        allow = set(all_q) - {qi}
        ctx = patch_token_reads_object(option_span, allow, block_object_reads_out=True)
        sc = score_pair(model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], ctx)
        loo.append({
            "query_idx": qi,
            "token": labels[qi],
            "role": token_role_label(qi, roles, option_span),
            "p_wk": sc["wk"]["prob"],
            "p_cf": sc["cf"]["prob"],
            "prior_margin": sc["prior_margin"],
            "delta_prior_margin": base_margin - sc["prior_margin"],
            "delta_p_wk": base_pwk - sc["wk"]["prob"],
        })
    loo.sort(key=lambda r: -r["delta_prior_margin"])

    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "prompt": prompt,
        "option_span": option_span,
        "sealed": sealed,
        "baseline": base,
        "blind": blind,
        "all_open": all_open,
        "baseline_loo_top": base_loo_top,
        "all_open_loo_ranked": loo,
        "all_open_loo_top": loo[:15],
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--picked_json", type=Path, default=OUT_DEFAULT / "picked_tasks.json")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(args.picked_json.read_text())

    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    md = [
        "# Size strong-prior: baseline vs blind vs all_open (+ LOO)",
        "",
        "no_img. Absolute full-vocab P. all_open = others→option open, option→out blocked.",
        "",
        "| Task | WK vs CF | base P(WK) | base P(CF) | blind P(WK) | open P(WK) | open P(CF) | open #1 LOO | Δmargin |",
        "|------|----------|------------|------------|-------------|------------|------------|-------------|---------|",
    ]

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        prev_path = args.out_dir / f"task_{ex['object'].replace(chr(39), '')}.json"
        prev = json.loads(prev_path.read_text()) if prev_path.exists() else None
        print(f"\n######## {ex['object']} ########", flush=True)
        rec = run_task(model, processor, ex, args, baseline_rec=prev)
        rows.append(rec)
        b, bl, ao = rec["baseline"], rec["blind"], rec["all_open"]
        top = rec["all_open_loo_top"][0] if rec["all_open_loo_top"] else {}
        print(
            f"  base  P(WK)={b['p_wk']:.4f} P(CF)={b['p_cf']:.3e} margin={b['prior_margin']:+.4f}",
            flush=True,
        )
        print(
            f"  blind P(WK)={bl['p_wk']:.3e} P(CF)={bl['p_cf']:.3e} margin={bl['prior_margin']:+.3e}",
            flush=True,
        )
        print(
            f"  open  P(WK)={ao['p_wk']:.4f} P(CF)={ao['p_cf']:.3e} margin={ao['prior_margin']:+.4f}",
            flush=True,
        )
        print("  all_open LOO top-8:", flush=True)
        for r in rec["all_open_loo_top"][:8]:
            print(
                f"    qi={r['query_idx']:3d} {r['token']!r:18s} {r['role']:14s} "
                f"Δmargin={r['delta_prior_margin']:+.3e} ΔPwk={r['delta_p_wk']:+.3e} "
                f"→ Pwk={r['p_wk']:.3e}",
                flush=True,
            )
        md.append(
            f"| {ex['object']} | {ex['wk_answer']} vs {ex['cf_answer']} | "
            f"{b['p_wk']:.3f} | {b['p_cf']:.3e} | {bl['p_wk']:.3e} | "
            f"{ao['p_wk']:.3f} | {ao['p_cf']:.3e} | {top.get('token','')!r} | "
            f"{top.get('delta_prior_margin', 0):+.3f} |"
        )
        # merge into existing task file
        if prev is not None:
            prev["blind"] = bl
            prev["all_open"] = ao
            prev["all_open_loo_ranked"] = rec["all_open_loo_ranked"]
            prev["all_open_loo_top"] = rec["all_open_loo_top"]
            prev_path.write_text(json.dumps(prev, indent=2))
        else:
            safe = ex["object"].replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary_with_all_open.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary_with_all_open.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
