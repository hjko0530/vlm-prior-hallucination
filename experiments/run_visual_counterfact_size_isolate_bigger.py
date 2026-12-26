#!/usr/bin/env python3
"""Bidirectional isolate of the 'bigger' token: no attention with anyone else.

Settings: no_img, WK_clear, CF_clear.
Compare baseline vs bigger-isolated absolute P(WK)/P(CF).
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

from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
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
    / "visual_counterfact_size_isolate_bigger_clear_noimg"
)
OUT_SWAP_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_isolate_bigger_option_swap"
)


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
        "p_wk": wk["prob"],
        "p_cf": cf["prob"],
        "prior_margin": wk["prob"] - cf["prob"],
        "winner": "WK" if wk["prob"] > cf["prob"] else "CF",
        "wk_form": wk["form"],
        "cf_form": cf["form"],
    }


def find_bigger_span(tok, ids: list[int]) -> list[int]:
    for cand in ("bigger", " bigger", "Bigger"):
        hit = find_token_span(tok, ids, cand)
        if hit:
            return hit
    # fallback: scan decoded labels
    labels = [tok.decode([i]) for i in ids]
    for i, t in enumerate(labels):
        if t.strip().lower() == "bigger":
            return [i]
    raise RuntimeError("bigger token not found")


def eval_setting(model, processor, ex, prompt, image):
    tok = processor.tokenizer
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    bigger = find_bigger_span(tok, ids)
    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )
    # bidirectional isolate: allowed_queries=empty, block_object_reads_out=True
    iso = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        patch_token_reads_object(bigger, set(), block_object_reads_out=True),
    )
    return {
        "bigger_span": bigger,
        "bigger_tokens": [labels[i] for i in bigger],
        "n_tokens": len(ids),
        "baseline": base,
        "bigger_isolated": {
            **iso,
            "delta_p_wk": base["p_wk"] - iso["p_wk"],
            "delta_p_cf": base["p_cf"] - iso["p_cf"],
            "delta_margin": base["prior_margin"] - iso["prior_margin"],
            "winner_flipped": base["winner"] != iso["winner"],
        },
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--option_swap",
        action="store_true",
        help="Also evaluate swapped option order (orig vs swap under bigger-isolate).",
    )
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = OUT_SWAP_DEFAULT if args.option_swap else OUT_DEFAULT

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    by_idx = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    picked = json.loads(PICKED.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    order_modes = [("orig", False)]
    if args.option_swap:
        order_modes = [("orig", False), ("swap", True)]
        print(
            "isolate 'bigger' + option order swap on no_img / clear WK / clear CF",
            flush=True,
        )
    else:
        print("isolate 'bigger' on no_img / clear WK / clear CF", flush=True)

    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    if args.option_swap:
        md = [
            "# Bidirectional isolate of `bigger` + option order swap",
            "",
            "No attention between `bigger` and any other token (both directions).",
            "`swap` = reverse WK/CF option order in the prompt vs default.",
            "",
            "| Task | order | setting | base P(WK) | base P(CF) | iso P(WK) | iso P(CF) | base win | iso win |",
            "|------|-------|---------|------------|------------|-----------|-----------|----------|---------|",
        ]
    else:
        md = [
            "# Bidirectional isolate of `bigger`",
            "",
            "No attention between `bigger` and any other token (both directions).",
            "",
            "| Task | setting | base P(WK) | base P(CF) | iso P(WK) | iso P(CF) | ΔP(WK) | ΔP(CF) | base win | iso win |",
            "|------|---------|------------|------------|-----------|-----------|--------|--------|----------|---------|",
        ]

    for meta in picked:
        ex = by_idx[meta["row_idx"]]
        default_first = default_wk_first(ex["row_idx"], args.seed)
        wk0 = decode_image(ex["original_image"])
        cf0 = decode_image(ex["counterfact_image"])
        wk0, cf0 = resize_pair(wk0, cf0, args.max_side)

        print(f"\n######## {ex['object']} ########", flush=True)
        rec = {
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "default_wk_first": default_first,
        }

        for order_tag, do_swap in order_modes:
            wk_first = (not default_first) if do_swap else default_first
            prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
            first, second = (
                (ex["wk_answer"], ex["cf_answer"])
                if wk_first
                else (ex["cf_answer"], ex["wk_answer"])
            )
            order_rec = {
                "wk_first": wk_first,
                "first_option": first,
                "second_option": second,
                "prompt": prompt,
            }
            print(
                f"  [{order_tag}] wk_first={wk_first}  {first} | {second}",
                flush=True,
            )
            for tag, img in (("no_img", None), ("WK_clear", wk0), ("CF_clear", cf0)):
                ev = eval_setting(model, processor, ex, prompt, img)
                order_rec[tag] = ev
                b, iso = ev["baseline"], ev["bigger_isolated"]
                print(
                    f"    {tag}: bigger={ev['bigger_tokens']!r} @ {ev['bigger_span']}",
                    flush=True,
                )
                print(
                    f"      base  win={b['winner']} P(WK)={b['p_wk']:.4f} P(CF)={b['p_cf']:.3e}",
                    flush=True,
                )
                print(
                    f"      iso   win={iso['winner']} P(WK)={iso['p_wk']:.4f} P(CF)={iso['p_cf']:.3e} "
                    f"ΔPwk={iso['delta_p_wk']:+.4f} ΔPcf={iso['delta_p_cf']:+.4f}",
                    flush=True,
                )
                if args.option_swap:
                    md.append(
                        f"| {ex['object']} | {order_tag} | {tag} | "
                        f"{b['p_wk']:.3f} | {b['p_cf']:.3e} | "
                        f"{iso['p_wk']:.3f} | {iso['p_cf']:.3e} | "
                        f"{b['winner']} | {iso['winner']} |"
                    )
                else:
                    md.append(
                        f"| {ex['object']} | {tag} | {b['p_wk']:.3f} | {b['p_cf']:.3e} | "
                        f"{iso['p_wk']:.3f} | {iso['p_cf']:.3e} | "
                        f"{iso['delta_p_wk']:+.3f} | {iso['delta_p_cf']:+.3f} | "
                        f"{b['winner']} | {iso['winner']} |"
                    )

            if args.option_swap:
                rec[order_tag] = order_rec
            else:
                rec["prompt"] = prompt
                rec["wk_first"] = wk_first
                for tag in ("no_img", "WK_clear", "CF_clear"):
                    rec[tag] = order_rec[tag]

        if args.option_swap:
            # Δswap under bigger-isolate for each image setting
            deltas = {}
            for tag in ("no_img", "WK_clear", "CF_clear"):
                o = rec["orig"][tag]["bigger_isolated"]
                s = rec["swap"][tag]["bigger_isolated"]
                deltas[tag] = {
                    "iso_delta_p_wk": s["p_wk"] - o["p_wk"],
                    "iso_delta_p_cf": s["p_cf"] - o["p_cf"],
                    "iso_winner_flip": o["winner"] != s["winner"],
                    "base_delta_p_wk": (
                        rec["swap"][tag]["baseline"]["p_wk"]
                        - rec["orig"][tag]["baseline"]["p_wk"]
                    ),
                    "base_winner_flip": (
                        rec["orig"][tag]["baseline"]["winner"]
                        != rec["swap"][tag]["baseline"]["winner"]
                    ),
                }
                print(
                    f"  Δswap[{tag}] iso: ΔPwk={deltas[tag]['iso_delta_p_wk']:+.4f} "
                    f"ΔPcf={deltas[tag]['iso_delta_p_cf']:+.4f} "
                    f"flip={deltas[tag]['iso_winner_flip']}",
                    flush=True,
                )
            rec["swap_deltas"] = deltas

        rows.append(rec)
        (args.out_dir / f"task_{ex['object']}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
