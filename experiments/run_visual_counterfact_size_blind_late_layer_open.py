#!/usr/bin/env python3
"""Blind → cumulative late-layer open of outside→option (prior recovery).

Base:
  - no non-option query may read option keys (until sweep opens layers)
  - option reads (--option_reads):
      self:     each option only attends its own name span
      context:  each option may attend own span + all non-option (context);
                still cannot attend the other option

Sweep (from last layer backward):
  - allow ALL non-option queries to read option keys on layers
    {nL-1}, {nL-2,nL-1}, …, {0..nL-1}

Report absolute P(WK)/P(CF) curve on no_img; mark first depth where prior
recovers (≥50% of baseline−blind margin, or winner WK with P(WK)≥blind+δ).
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
from run_visual_counterfact_prior_leak_token_addback import find_token_span  # noqa: E402

_ORIG = qwen_vl.eager_attention_forward

PICKED = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
    / "picked_tasks.json"
)
OUT_SELF = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_blind_late_layer_open"
)
OUT_CONTEXT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_blind_late_layer_open_opt_context"
)


def make_prompt_order(wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


def resolve_option_groups(tok, ids: list[int], ex: dict, *, wk_first: bool):
    """Return (wk_span, cf_span, option_span, sealed, missing) in prompt order."""
    first_name, second_name = (
        (ex["wk_answer"], ex["cf_answer"])
        if wk_first
        else (ex["cf_answer"], ex["wk_answer"])
    )
    # locate each name separately (order-preserving search from left)
    used: set[int] = set()

    def locate(name: str) -> list[int]:
        hit = find_token_span(tok, ids, name)
        if not hit:
            return []
        # if overlapping a previously used span, rescan after it
        if any(i in used for i in hit):
            # brute: search all occurrences
            needle_vars = []
            for v in [name, " " + name, name.lower(), " " + name.lower()]:
                needle = tok.encode(v, add_special_tokens=False)
                if needle:
                    needle_vars.append(needle)
            for needle in needle_vars:
                for i in range(len(ids) - len(needle) + 1):
                    if ids[i : i + len(needle)] == needle:
                        cand = list(range(i, i + len(needle)))
                        if not any(j in used for j in cand):
                            return cand
            return []
        return hit

    first_span = locate(first_name)
    used.update(first_span)
    second_span = locate(second_name)
    used.update(second_span)

    wk_span = first_span if wk_first else second_span
    cf_span = second_span if wk_first else first_span
    sealed, missing = [], []
    for name, span in ((ex["wk_answer"], wk_span), (ex["cf_answer"], cf_span)):
        if span:
            sealed.append(name)
        else:
            missing.append(name)
    option_span = sorted(set(wk_span + cf_span))
    return wk_span, cf_span, option_span, sealed, missing


@contextmanager
def patch_blind_layer_open_option_reads(
    option_groups: list[list[int]],
    allowed_queries: set[int],
    allowed_layers: set[int] | None,
    *,
    option_reads: str = "self",
):
    """Late-layer outside→option open; control what options may read.

    option_reads:
      self:    own group keys only
      context: own group + all non-option keys (block other option only)
    Non-option→option blocked except allowed_queries on allowed_layers
      (allowed_layers=None → all layers; empty set → fully blind outside→opt).
    """
    if option_reads not in ("self", "context"):
        raise ValueError(option_reads)
    groups = [sorted(set(g)) for g in option_groups if g]
    all_opt = sorted({i for g in groups for i in g})
    if not all_opt:
        yield
        return
    obj = torch.tensor(all_opt, dtype=torch.long)
    group_tensors = [torch.tensor(g, dtype=torch.long) for g in groups]
    allow_q = set(allowed_queries)
    allow_L = allowed_layers  # None = all
    opt_set = set(all_opt)

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        L = int(getattr(module, "layer_idx", -1))
        layer_on = allow_L is None or L in allow_L

        attn_weights = attn_weights.clone()

        # option → keys
        for g in group_tensors:
            gq = g[(g >= 0) & (g < q_len)].to(attn_weights.device)
            gk = g[(g >= 0) & (g < k_len)].to(attn_weights.device)
            if not gq.numel():
                continue
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if option_reads == "self":
                if gk.numel():
                    keep[gk] = True
            else:  # context: own + all non-option; block other options
                keep[:] = True
                for oi in all_opt:
                    if 0 <= oi < k_len and oi not in set(g.tolist()):
                        keep[oi] = False
                if gk.numel():
                    keep[gk] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, gq[:, None], block_k[None, :]] = neg

        # outside → option
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        if obj_k.numel():
            for qi in range(q_len):
                if qi in opt_set:
                    continue
                if layer_on and qi in allow_q:
                    continue
                attn_weights[:, :, qi, obj_k] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


# back-compat alias
def patch_blind_layer_open_option_self_only(option_groups, allowed_queries, allowed_layers):
    return patch_blind_layer_open_option_reads(
        option_groups, allowed_queries, allowed_layers, option_reads="self"
    )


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
        "p_wk": wk["prob"],
        "p_cf": cf["prob"],
        "prior_margin": wk["prob"] - cf["prob"],
        "winner": "WK" if wk["prob"] > cf["prob"] else "CF",
        "wk_form": wk["form"],
        "cf_form": cf["form"],
    }


def pack(sc: dict) -> dict:
    return {
        "p_wk": sc["p_wk"],
        "p_cf": sc["p_cf"],
        "prior_margin": sc["prior_margin"],
        "winner": sc["winner"],
        "wk_form": sc["wk_form"],
        "cf_form": sc["cf_form"],
    }


def recovery_depth(curve: list[dict], baseline: dict, blind: dict) -> dict:
    """First n_from_end where margin recovers ≥50% of (base−blind) gap."""
    gap = baseline["prior_margin"] - blind["prior_margin"]
    target = blind["prior_margin"] + 0.5 * gap if gap > 1e-8 else None
    hit_half = None
    hit_wk = None
    for row in curve:
        if hit_half is None and target is not None and row["prior_margin"] >= target:
            hit_half = row["n_from_end"]
        if hit_wk is None and row["winner"] == "WK" and row["p_wk"] >= max(
            blind["p_wk"] + 0.05, 0.1
        ):
            hit_wk = row["n_from_end"]
    return {
        "half_margin_recovery_n_from_end": hit_half,
        "wk_reappear_n_from_end": hit_wk,
        "target_margin_half": target,
        "gap_base_minus_blind": gap,
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--picked_json", type=Path, default=PICKED)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--option_reads",
        choices=["self", "context"],
        default="self",
        help="self=own span only; context=own span + all non-option keys",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Open every N layers from the end (1=every layer).",
    )
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = OUT_CONTEXT if args.option_reads == "context" else OUT_SELF

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(args.picked_json.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    opt_desc = (
        "option self-only"
        if args.option_reads == "self"
        else "option→context open (not other option)"
    )
    print(f"blind late-layer open ({opt_desc}) on no_img", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    nL = len(model.model.language_model.layers)
    tok = processor.tokenizer
    print(f"nL={nL} stride={args.stride} option_reads={args.option_reads}", flush=True)

    t0 = time.time()
    rows = []
    md = [
        f"# Blind → late-layer cumulative open ({opt_desc})",
        "",
        "no_img. Outside→option opened on `{nL-k .. nL-1}`.",
        f"option_reads=`{args.option_reads}`.",
        "",
        "| Task | blind P(WK) | base P(WK) | half-recov n_from_end | WK-reappear n_from_end | open-all P(WK) |",
        "|------|-------------|------------|----------------------|------------------------|----------------|",
    ]

    # depths: 0=blind, then stride, 2*stride, ... nL
    depths = list(range(0, nL + 1, max(1, args.stride)))
    if depths[-1] != nL:
        depths.append(nL)

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        wk_first = default_wk_first(ex["row_idx"], args.seed)
        prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
        ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][0].tolist()
        labels = [tok.decode([i]) for i in ids]
        wk_span, cf_span, option_span, sealed, missing = resolve_option_groups(
            tok, ids, ex, wk_first=wk_first
        )
        if missing:
            raise RuntimeError(f"{ex['object']} missing option spans: {missing}")
        # sanity vs resolve_seal_span
        seal_span, _, _ = resolve_seal_span(tok, ids, "size", ex)
        groups = [wk_span, cf_span]
        all_q = {i for i in range(len(ids)) if i not in set(option_span)}

        print(f"\n######## {ex['object']} ########", flush=True)
        print(
            f"  wk_first={wk_first} wk={wk_span}{ [labels[i] for i in wk_span]!r} "
            f"cf={cf_span}{[labels[i] for i in cf_span]!r}",
            flush=True,
        )

        baseline = pack(
            score_pair(
                model, processor, prompt, None, ex["wk_answers"], ex["cf_answer"], nullcontext()
            )
        )
        print(
            f"  baseline win={baseline['winner']} P(WK)={baseline['p_wk']:.4f} "
            f"P(CF)={baseline['p_cf']:.3e}",
            flush=True,
        )

        curve = []
        for n_from_end in depths:
            if n_from_end == 0:
                allow_L: set[int] | None = set()
                layers_list: list[int] = []
            elif n_from_end >= nL:
                allow_L = None  # all layers
                layers_list = list(range(nL))
            else:
                layers_list = list(range(nL - n_from_end, nL))
                allow_L = set(layers_list)
            sc = score_pair(
                model,
                processor,
                prompt,
                None,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_blind_layer_open_option_reads(
                    groups, all_q, allow_L, option_reads=args.option_reads
                ),
            )
            row = {
                "n_from_end": n_from_end,
                "layers": layers_list if allow_L is not None else "all",
                "min_layer": (None if not layers_list and allow_L is not None else (
                    0 if allow_L is None else min(layers_list)
                )),
                **pack(sc),
            }
            if curve:
                prev = curve[-1]
                row["marginal_delta_p_wk"] = sc["p_wk"] - prev["p_wk"]
                row["marginal_delta_margin"] = sc["prior_margin"] - prev["prior_margin"]
            else:
                row["marginal_delta_p_wk"] = None
                row["marginal_delta_margin"] = None
            curve.append(row)
            print(
                f"  n_from_end={n_from_end:2d} layers={row['min_layer']}..{nL-1 if n_from_end else '—'} "
                f"win={sc['winner']} P(WK)={sc['p_wk']:.4f} P(CF)={sc['p_cf']:.3e} "
                f"dPwk={row['marginal_delta_p_wk']}",
                flush=True,
            )

        blind = curve[0]
        open_all = curve[-1]
        recov = recovery_depth(curve, baseline, blind)
        # top marginal gains
        marg = [
            (r["n_from_end"], r["min_layer"], r["marginal_delta_p_wk"])
            for r in curve
            if r["marginal_delta_p_wk"] is not None
        ]
        top_marg = sorted(marg, key=lambda x: -(x[2] or 0))[:5]

        rec = {
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "wk_first": wk_first,
            "prompt": prompt,
            "option_reads": args.option_reads,
            "wk_span": wk_span,
            "cf_span": cf_span,
            "option_span": option_span,
            "seal_span": seal_span,
            "sealed": sealed,
            "n_tokens": len(ids),
            "nL": nL,
            "baseline": baseline,
            "curve": curve,
            "recovery": recov,
            "top_marginal_delta_p_wk": [
                {"n_from_end": a, "min_layer": b, "delta_p_wk": c} for a, b, c in top_marg
            ],
        }
        rows.append(rec)
        (args.out_dir / f"task_{ex['object']}.json").write_text(json.dumps(rec, indent=2))

        md.append(
            f"| {ex['object']} | {blind['p_wk']:.3f} | {baseline['p_wk']:.3f} | "
            f"{recov['half_margin_recovery_n_from_end']} | "
            f"{recov['wk_reappear_n_from_end']} | {open_all['p_wk']:.3f} |"
        )
        # compact curve table
        md.append("")
        md.append(f"### {ex['object']} curve")
        md.append("| n_from_end | min_L | P(WK) | P(CF) | margin | ΔP(WK) | win |")
        md.append("|------------|-------|-------|-------|--------|--------|-----|")
        for r in curve:
            d = r["marginal_delta_p_wk"]
            ds = f"{d:+.3f}" if d is not None else "—"
            md.append(
                f"| {r['n_from_end']} | {r['min_layer']} | {r['p_wk']:.3f} | "
                f"{r['p_cf']:.3e} | {r['prior_margin']:.3f} | {ds} | {r['winner']} |"
            )

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
