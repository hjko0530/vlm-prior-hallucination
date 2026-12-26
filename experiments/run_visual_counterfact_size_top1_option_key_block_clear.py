#!/usr/bin/env python3
"""Clear WK/CF: block top-1 option→key (excluding option self) vs baseline.

Top-1 from no_img option→key LOO after removing all option_span keys.
Intervention: option queries cannot attend that key (else baseline).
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
    decode_image,
    load_dataset_examples,
    load_model,
    resize_pair,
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
    / "visual_counterfact_size_top1_option_key_block_clear"
)


@contextmanager
def patch_option_cannot_read_keys(option_positions: list[int], blocked_keys: set[int]):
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


def resolve_key_on_seq(labels: list[str], option_span: list[int], top1: dict) -> tuple[int, str]:
    """Map no_img top1 key onto current (image) sequence."""
    tok = top1["token"]
    role = top1["role"]
    # system newline after <|im_start|> system
    if tok == "\n" and top1["key_idx"] == 2:
        if len(labels) > 2 and labels[2] == "\n":
            return 2, "system_nl"
    # comma immediately before first option
    if tok.strip() == ",":
        lo = min(option_span)
        for i in range(lo - 1, -1, -1):
            if labels[i].strip() == ",":
                return i, "comma_before_options"
    # generic: last match of token before options
    lo = min(option_span)
    for i in range(lo - 1, -1, -1):
        if labels[i] == tok:
            return i, f"match_before_opt:{tok!r}"
    raise RuntimeError(f"cannot resolve {top1} on seq")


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


def pack(sc):
    winner = "WK" if sc["wk"]["prob"] > sc["cf"]["prob"] else "CF"
    return {
        "p_wk": sc["wk"]["prob"],
        "p_cf": sc["cf"]["prob"],
        "prior_margin": sc["prior_margin"],
        "winner": winner,
        "wk_form": sc["wk"]["form"],
        "cf_form": sc["cf"]["form"],
    }


def eval_image(model, processor, ex, prompt, image, top1):
    tok = processor.tokenizer
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(missing)
    ki, how = resolve_key_on_seq(labels, option_span, top1)
    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    blocked = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_option_cannot_read_keys(option_span, {ki}),
    )
    bp, kp = pack(base), pack(blocked)
    return {
        "block_key_idx": ki,
        "block_token": labels[ki],
        "block_resolve": how,
        "baseline": bp,
        "blocked": {
            **kp,
            "delta_p_wk": bp["p_wk"] - kp["p_wk"],
            "delta_p_cf": bp["p_cf"] - kp["p_cf"],
            "delta_margin": bp["prior_margin"] - kp["prior_margin"],
            "winner_flipped": bp["winner"] != kp["winner"],
        },
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(PICKED.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # build top1 excl all option keys
    top1_by_obj = {}
    for meta in picked:
        loo = json.loads((LOO_DIR / f"task_{meta['object']}.json").read_text())
        span = set(loo["option_span"])
        filt = [r for r in loo["loo_ranked"] if r["key_idx"] not in span]
        top1_by_obj[meta["object"]] = filt[0]

    print("clear WK/CF: block top1 option→key (excl option self)", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    md = [
        "# Clear images: block top-1 option→key (excl option tokens)",
        "",
        "Top-1 from no_img LOO after removing all option_span keys.",
        "Block = option cannot attend that key. Acc ≈ winner (argmax P).",
        "",
        "| Task | top1 | img | base winner | block winner | base P(WK) | block P(WK) | base P(CF) | block P(CF) | flip? |",
        "|------|------|-----|-------------|--------------|------------|-------------|------------|-------------|-------|",
    ]

    # aggregate acc
    acc = {
        "WK_clear": {"base_wk": 0, "block_wk": 0, "n": 0},
        "CF_clear": {"base_cf": 0, "block_cf": 0, "n": 0},
    }

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        top1 = top1_by_obj[ex["object"]]
        wk_first = default_wk_first(ex["row_idx"], args.seed)
        prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
        wk0 = decode_image(ex["original_image"])
        cf0 = decode_image(ex["counterfact_image"])
        wk0, cf0 = resize_pair(wk0, cf0, args.max_side)

        print(
            f"\n######## {ex['object']} top1={top1['token']!r} (no_img ki={top1['key_idx']}) ########",
            flush=True,
        )
        rec = {
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "prompt": prompt,
            "no_img_top1": top1,
        }
        for tag, img in (("WK_clear", wk0), ("CF_clear", cf0)):
            ev = eval_image(model, processor, ex, prompt, img, top1)
            rec[tag] = ev
            b, k = ev["baseline"], ev["blocked"]
            print(
                f"  {tag}: block ki={ev['block_key_idx']} {ev['block_token']!r} ({ev['block_resolve']})",
                flush=True,
            )
            print(
                f"    base  winner={b['winner']} P(WK)={b['p_wk']:.4f} P(CF)={b['p_cf']:.3e}",
                flush=True,
            )
            print(
                f"    block winner={k['winner']} P(WK)={k['p_wk']:.4f} P(CF)={k['p_cf']:.3e} "
                f"ΔPwk={k['delta_p_wk']:+.4f} flip={k['winner_flipped']}",
                flush=True,
            )
            md.append(
                f"| {ex['object']} | {top1['token']!r} | {tag} | {b['winner']} | {k['winner']} | "
                f"{b['p_wk']:.3f} | {k['p_wk']:.3f} | {b['p_cf']:.3e} | {k['p_cf']:.3e} | "
                f"{'Y' if k['winner_flipped'] else 'N'} |"
            )
            if tag == "WK_clear":
                acc[tag]["n"] += 1
                acc[tag]["base_wk"] += int(b["winner"] == "WK")
                acc[tag]["block_wk"] += int(k["winner"] == "WK")
            else:
                acc[tag]["n"] += 1
                acc[tag]["base_cf"] += int(b["winner"] == "CF")
                acc[tag]["block_cf"] += int(k["winner"] == "CF")

        rows.append(rec)
        (args.out_dir / f"task_{ex['object']}.json").write_text(json.dumps(rec, indent=2))

    md += [
        "",
        "## Accuracy (winner vs image-appropriate label)",
        "",
        f"- WK_clear: prefer WK — base {acc['WK_clear']['base_wk']}/{acc['WK_clear']['n']} "
        f"→ block {acc['WK_clear']['block_wk']}/{acc['WK_clear']['n']}",
        f"- CF_clear: prefer CF — base {acc['CF_clear']['base_cf']}/{acc['CF_clear']['n']} "
        f"→ block {acc['CF_clear']['block_cf']}/{acc['CF_clear']['n']}",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(
        json.dumps({"tasks": rows, "acc": acc}, indent=2)
    )
    print("\nACC:", json.dumps(acc), flush=True)
    print(f"DONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
