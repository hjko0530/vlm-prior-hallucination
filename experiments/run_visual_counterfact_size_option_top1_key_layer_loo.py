#!/usr/bin/env python3
"""no_img: per-layer LOO of option→top1-key attention.

Top-1 key = best option→key from prior LOO after excluding option_span.
Trial(L) = block option queries → that key ONLY on layer L.
Rank layers by ΔP(WK) absolute full-vocab.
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

_ORIG = qwen_vl.eager_attention_forward

LOO_DIR = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_option_reads_key"
)
PICKED = LOO_DIR.parent / "visual_counterfact_size_baseline_loo_prior_drop" / "picked_tasks.json"
OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_option_top1_key_layer_loo_no_img"
)


@contextmanager
def patch_option_cannot_read_keys_on_layers(
    option_positions: list[int],
    blocked_keys: set[int],
    only_layers: set[int] | None,
):
    """Block option→blocked_keys; if only_layers set, only on those layers."""
    if not option_positions or not blocked_keys:
        yield
        return
    obj = torch.tensor(sorted(set(option_positions)), dtype=torch.long)
    block_k = torch.tensor(sorted(set(blocked_keys)), dtype=torch.long)
    allow_L = only_layers  # None = all layers

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        L = int(getattr(module, "layer_idx", -1))
        layer_on = allow_L is None or L in allow_L
        if layer_on:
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
        "wk_form": wk["form"],
        "cf_form": cf["form"],
    }


def get_n_layers(model) -> int:
    return len(model.model.language_model.layers)


def run_task(model, processor, ex, top1: dict, n_layers: int, args):
    tok = processor.tokenizer
    wk_first = default_wk_first(ex["row_idx"], args.seed)
    prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    image = None
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(missing)

    ki = int(top1["key_idx"])
    assert labels[ki] == top1["token"] or labels[ki].strip() == top1["token"].strip()

    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    # also all-layers block as reference
    allL = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_option_cannot_read_keys_on_layers(option_span, {ki}, None),
    )
    print(
        f"  baseline P(WK)={base['p_wk']:.4f}  allL-block P(WK)={allL['p_wk']:.4f} "
        f"key={ki} {labels[ki]!r}",
        flush=True,
    )

    layer_rows = []
    for L in range(n_layers):
        sc = score_pair(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
            patch_option_cannot_read_keys_on_layers(option_span, {ki}, {L}),
        )
        d_wk = base["p_wk"] - sc["p_wk"]
        d_m = base["prior_margin"] - sc["prior_margin"]
        layer_rows.append({
            "layer": L,
            "p_wk": sc["p_wk"],
            "p_cf": sc["p_cf"],
            "prior_margin": sc["prior_margin"],
            "delta_p_wk": d_wk,
            "delta_prior_margin": d_m,
        })
        if L % 7 == 0:
            print(f"    L{L:02d} ΔPwk={d_wk:+.4f} Pwk={sc['p_wk']:.4f}", flush=True)

    layer_rows.sort(key=lambda r: -r["delta_p_wk"])
    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "prompt": prompt,
        "option_span": option_span,
        "top1_key": {
            "key_idx": ki,
            "token": labels[ki],
            "role": top1.get("role"),
            "delta_p_wk_no_img_token_loo": top1.get("delta_p_wk"),
        },
        "baseline": base,
        "all_layers_block": allL,
        "layer_loo_ranked": layer_rows,
        "top10_layers": layer_rows[:10],
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(PICKED.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    top1_by_obj = {}
    for meta in picked:
        loo = json.loads((LOO_DIR / f"task_{meta['object']}.json").read_text())
        span = set(loo["option_span"])
        filt = [r for r in loo["loo_ranked"] if r["key_idx"] not in span]
        top1_by_obj[meta["object"]] = filt[0]

    print("no_img layer LOO: option→top1-key", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    n_layers = get_n_layers(model)
    print(f"n_layers={n_layers}", flush=True)

    t0 = time.time()
    rows = []
    md = [
        "# no_img layer LOO: block option→top1-key on one layer",
        "",
        "Top-1 key excludes option_span. Ranked by ΔP(WK).",
        "",
        "| Task | key | allL ΔP(WK) | #1 layer | ΔP(WK) | #2 | ΔP(WK) | #3 | ΔP(WK) |",
        "|------|-----|-------------|----------|--------|----|--------|----|--------|",
    ]
    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        top1 = top1_by_obj[ex["object"]]
        print(
            f"\n######## {ex['object']} key={top1['key_idx']} {top1['token']!r} ########",
            flush=True,
        )
        rec = run_task(model, processor, ex, top1, n_layers, args)
        rows.append(rec)
        print("  top-8 layers:", flush=True)
        for r in rec["top10_layers"][:8]:
            print(
                f"    L{r['layer']:02d} ΔPwk={r['delta_p_wk']:+.4f} "
                f"Pwk={r['p_wk']:.4f} Pcf={r['p_cf']:.3e}",
                flush=True,
            )
        t = rec["top10_layers"]
        all_d = rec["baseline"]["p_wk"] - rec["all_layers_block"]["p_wk"]
        md.append(
            f"| {ex['object']} | {rec['top1_key']['token']!r} | {all_d:+.3f} | "
            f"L{t[0]['layer']} | {t[0]['delta_p_wk']:+.3f} | "
            f"L{t[1]['layer']} | {t[1]['delta_p_wk']:+.3f} | "
            f"L{t[2]['layer']} | {t[2]['delta_p_wk']:+.3f} |"
        )
        (args.out_dir / f"task_{ex['object']}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
