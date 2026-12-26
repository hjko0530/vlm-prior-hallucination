#!/usr/bin/env python3
"""From baseline: LOO block option→key (what options can read).

Base = unpatched.
Trial(ki) = option-span queries cannot attend to key position ki;
            everything else unrestricted.

Rank by drop in absolute full-vocab P(WK) on no_img.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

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

_ORIG = qwen_vl.eager_attention_forward

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_option_reads_key"
)
PICKED = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
    / "picked_tasks.json"
)


@contextmanager
def patch_option_cannot_read_keys(option_positions: list[int], blocked_keys: set[int]):
    """Block option queries → specific key indices only."""
    if not option_positions or not blocked_keys:
        yield
        return
    obj = torch.tensor(sorted(set(option_positions)), dtype=torch.long)
    block_k = torch.tensor(sorted(set(blocked_keys)), dtype=torch.long)

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        bk = block_k[(block_k >= 0) & (block_k < k_len)].to(attn_weights.device)
        if obj_q.numel() and bk.numel():
            attn_weights = attn_weights.clone()
            attn_weights[:, :, obj_q[:, None], bk[None, :]] = neg
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


def make_prompt_order(wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


def key_role_label(ki: int, roles: dict, span: list[int], labels: list[str]) -> str:
    for name in ALL_ROLES:
        if roles.get(name) == ki:
            return name
    if ki in set(span):
        return "option_self"
    if ki < min(span):
        return "left_context"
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


def run_task(model, processor, ex, args):
    tok = processor.tokenizer
    wk_first = default_wk_first(ex["row_idx"], args.seed)
    prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    image = None
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(missing)
    try:
        roles = find_roles(labels, option_span)
    except Exception:
        roles = {r: None for r in CASCADE_ROLES}

    # Under causal attn, options can only see keys <= max(option).
    # LOO those keys (including other option tokens / left context).
    max_opt = max(option_span)
    candidate_keys = list(range(0, max_opt + 1))

    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    print(
        f"  baseline P(WK)={base['wk']['prob']:.4f} P(CF)={base['cf']['prob']:.3e} "
        f"margin={base['prior_margin']:+.4f}  n_keys={len(candidate_keys)}",
        flush=True,
    )

    loo = []
    for ki in candidate_keys:
        ctx = patch_option_cannot_read_keys(option_span, {ki})
        sc = score_pair(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], ctx
        )
        d_wk = base["wk"]["prob"] - sc["wk"]["prob"]
        d_m = base["prior_margin"] - sc["prior_margin"]
        loo.append({
            "key_idx": ki,
            "token": labels[ki],
            "role": key_role_label(ki, roles, option_span, labels),
            "p_wk": sc["wk"]["prob"],
            "p_cf": sc["cf"]["prob"],
            "prior_margin": sc["prior_margin"],
            "delta_p_wk": d_wk,
            "delta_prior_margin": d_m,
        })
        if ki % 20 == 0:
            print(f"    LOO key={ki}/{max_opt}", flush=True)

    loo.sort(key=lambda r: -r["delta_p_wk"])
    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "prompt": prompt,
        "option_span": option_span,
        "sealed": sealed,
        "n_tokens": len(ids),
        "baseline": {
            "p_wk": base["wk"]["prob"],
            "p_cf": base["cf"]["prob"],
            "prior_margin": base["prior_margin"],
            "wk_form": base["wk"],
            "cf_form": base["cf"],
        },
        "loo_ranked": loo,
        "top15": loo[:15],
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--picked_json", type=Path, default=PICKED)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(args.picked_json.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print("baseline LOO: block option→key (no_img)", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    md = [
        "# Baseline LOO: block option→key (what options can read)",
        "",
        "no_img. Base=unpatched. Trial=option queries cannot attend one key ki.",
        "Ranked by ΔP(WK) absolute full-vocab.",
        "",
        "| Task | base P(WK) | #1 key | role | ΔP(WK) | #2 | ΔP(WK) |",
        "|------|------------|--------|------|--------|----|--------|",
    ]
    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        print(f"\n######## {ex['object']} ########", flush=True)
        rec = run_task(model, processor, ex, args)
        rows.append(rec)
        print("  top-10 (drop P(WK) most):", flush=True)
        for r in rec["top15"][:10]:
            print(
                f"    ki={r['key_idx']:3d} {r['token']!r:18s} {r['role']:14s} "
                f"ΔPwk={r['delta_p_wk']:+.4f} → Pwk={r['p_wk']:.4f} "
                f"Pcf={r['p_cf']:.3e}",
                flush=True,
            )
        t1, t2 = rec["top15"][0], rec["top15"][1] if len(rec["top15"]) > 1 else {}
        md.append(
            f"| {ex['object']} | {rec['baseline']['p_wk']:.3f} | "
            f"{t1['token']!r} | {t1['role']} | {t1['delta_p_wk']:+.3f} | "
            f"{t2.get('token', '')!r} | {t2.get('delta_p_wk', 0):+.3f} |"
        )
        safe = ex["object"].replace("'", "")
        (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
