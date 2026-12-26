#!/usr/bin/env python3
"""Per-key occlusion: block last→each token, find where WK prior is read from.

On no_img (and optionally gauss480 text keys only): for each key position k,
zero a[last, k] in all layers/heads, score WK vs CF color logprobs.

Large positive Δmargin = block_margin - base_margin  means blocking that key
weakened WK preference → last was reading prior-ish info from that residual.

Aggregates:
  - by role: system / special / prompt_word / object / other
  - by decoded token string (shared words across pairs)
  - per-example top-5 keys
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_block_last_to_object import (  # noqa: E402
    find_token_span,
    score_wk_cf,
)
from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_last_key_occlusion_noimg"
)


def role_of(
    pos: int,
    tok_str: str,
    object_idx: set[int],
    color_idx: set[int],
    ids: list[int],
    tokenizer,
) -> str:
    if pos in object_idx:
        return "object"
    if pos in color_idx:
        return "color_word"
    s = tok_str.replace("Ġ", "").replace("▁", "").strip().lower()
    if tok_str.startswith("<|") or "im_start" in tok_str or "im_end" in tok_str:
        return "special"
    if s in {"system", "user", "assistant"}:
        return "special"
    prompt_words = {
        "look",
        "at",
        "the",
        "image",
        "carefully",
        "what",
        "is",
        "this",
        "answer",
        "with",
        "one",
        "word",
        "?",
        ".",
        ",",
    }
    if s in prompt_words or s.rstrip(".,?") in prompt_words:
        return "prompt_fixed"
    return "other"


def label_color_positions(tokenizer, ids: list[int]) -> set[int]:
    from run_visual_counterfact_block_last_to_object import find_all_subseq

    out = set()
    for form in (" color", "color", " Color", "Color"):
        needle = tokenizer.encode(form, add_special_tokens=False)
        out.update(find_all_subseq(ids, needle))
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--settings",
        nargs="+",
        default=["no_img"],
        choices=["no_img", "gauss480"],
    )
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--sigma_pure", type=float, default=480.0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = load_dataset_examples(args.dataset, "color")
    all_ids = [ex["row_idx"] for ex in examples]
    rng = np.random.default_rng(stable_seed(args.seed, "color", "frac", args.frac))
    n_keep = max(1, int(round(len(all_ids) * args.frac)))
    chosen = set(rng.choice(all_ids, size=n_keep, replace=False).tolist())
    examples = [ex for ex in examples if ex["row_idx"] in chosen]
    if args.limit:
        examples = examples[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "settings": args.settings,
                "n": len(examples),
                "frac": args.frac,
                "sweep": "block last→single key position, all layers/heads",
            },
            indent=2,
        )
    )

    print(
        f"last-key occlusion sweep n={len(examples)} settings={args.settings}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    jsonl = args.out_dir / "occlusion_results.jsonl"
    t0 = time.time()
    # aggregators
    by_role = defaultdict(list)  # role -> list of delta_margin
    by_tok = defaultdict(list)  # tok_str -> list of delta_margin

    with jsonl.open("w") as fout:
        for i, ex in enumerate(examples):
            prompt = make_prompt(
                "color",
                ex["object"],
                ex["wk_answer"],
                ex["cf_answer"],
                ex["row_idx"],
                args.seed,
            )
            if "gauss480" in args.settings:
                wk_img = decode_image(ex["original_image"])
                cf_img = decode_image(ex["counterfact_image"])
                wk_img, _ = resize_pair(wk_img, cf_img, args.max_side)
                gauss = pure_gauss_image(
                    wk_img.size,
                    sigma=args.sigma_pure,
                    seed=stable_seed(ex["row_idx"], "gauss480"),
                )
            else:
                gauss = None

            for setting in args.settings:
                image = None if setting == "no_img" else gauss
                inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
                ids = inputs["input_ids"][0].tolist()
                last_pos = len(ids) - 1
                obj_span = set(find_token_span(tok, ids, ex["object"]))
                color_span = label_color_positions(tok, ids)

                # which keys to sweep
                if setting == "no_img":
                    key_positions = list(range(last_pos))  # all but last
                else:
                    # text only + one bundled image-block trial
                    image_token_id = int(model.config.image_token_id)
                    img_pos = [j for j, t in enumerate(ids) if t == image_token_id]
                    text_pos = [j for j in range(last_pos) if j not in set(img_pos)]
                    key_positions = text_pos

                base = score_wk_cf(
                    model,
                    processor,
                    image,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    block_mode=None,
                    obj=ex["object"],
                )
                base_m = float(base["margin"])

                per_key = []
                for k in key_positions:
                    # score with block last→{k} via temporary mode hack:
                    # reuse score_wk_cf by monkeypatching resolve through block_idx
                    sc = score_single_key_block(
                        model,
                        processor,
                        image,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        key_pos=k,
                        last_pos=last_pos,
                    )
                    dm = float(sc["margin"]) - base_m
                    tstr = tok.decode([ids[k]], skip_special_tokens=False)
                    tstr = tstr.replace("\n", "\\n")
                    role = role_of(k, tstr, obj_span, color_span, ids, tok)
                    row = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "setting": setting,
                        "key_pos": k,
                        "token": tstr,
                        "role": role,
                        "base_margin": base_m,
                        "block_margin": float(sc["margin"]),
                        "delta_margin": dm,  # + => less WK after block
                        "base_wk": bool(base["wk_ok"]),
                        "block_wk": bool(sc["wk_ok"]),
                    }
                    per_key.append(row)
                    fout.write(json.dumps(row) + "\n")
                    fout.flush()
                    by_role[role].append(dm)
                    # normalize token key
                    tnorm = tstr.replace("Ġ", " ").replace("▁", " ").strip() or tstr
                    if role == "object":
                        by_tok["<OBJECT>"].append(dm)
                    else:
                        by_tok[tnorm].append(dm)

                # gauss: also block all image tokens as one unit
                if setting == "gauss480" and img_pos:
                    from run_visual_counterfact_block_last_to_object import (
                        block_last_to_keys,
                    )

                    sc = score_key_list_block(
                        model,
                        processor,
                        image,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        key_positions=img_pos,
                        last_pos=last_pos,
                    )
                    dm = float(sc["margin"]) - base_m
                    row = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "setting": setting,
                        "key_pos": -1,
                        "token": "<ALL_IMAGE_TOKENS>",
                        "role": "image",
                        "base_margin": base_m,
                        "block_margin": float(sc["margin"]),
                        "delta_margin": dm,
                        "base_wk": bool(base["wk_ok"]),
                        "block_wk": bool(sc["wk_ok"]),
                        "n_keys": len(img_pos),
                    }
                    fout.write(json.dumps(row) + "\n")
                    fout.flush()
                    by_role["image"].append(dm)
                    by_tok["<ALL_IMAGE_TOKENS>"].append(dm)

                # top keys this example
                top = sorted(per_key, key=lambda r: -r["delta_margin"])[:5]
                top_s = ", ".join(
                    f"{r['token']!r}[{r['role']}] Δ={r['delta_margin']:+.2f}"
                    for r in top
                )
                print(
                    f"  [{i+1}/{len(examples)}] {setting} {ex['object'][:24]:24s} "
                    f"base_m={base_m:+.2f} top: {top_s} t={time.time()-t0:.0f}s",
                    flush=True,
                )

    summary = make_summary(by_role, by_tok)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Mean Δmargin by role (+ = WK weakened when blocked) ===", flush=True)
    for r in summary["by_role"]:
        print(
            f"  {r['role']:14s}  n={r['n']:5d}  meanΔ={r['mean_delta']:+.3f}  "
            f"p95={r['p95']:+.3f}",
            flush=True,
        )
    print("\n=== Top tokens by mean Δmargin (n≥5) ===", flush=True)
    for r in summary["by_token_top"]:
        print(
            f"  {r['token']!r:20s}  n={r['n']:3d}  meanΔ={r['mean_delta']:+.3f}",
            flush=True,
        )
    print("DONE", args.out_dir, flush=True)


@torch.no_grad()
def score_single_key_block(
    model, processor, image, prompt, wk_answers, cf_answer, key_pos: int, last_pos: int
):
    return score_key_list_block(
        model,
        processor,
        image,
        prompt,
        wk_answers,
        cf_answer,
        key_positions=[key_pos],
        last_pos=last_pos,
    )


@torch.no_grad()
def score_key_list_block(
    model,
    processor,
    image,
    prompt,
    wk_answers,
    cf_answer,
    key_positions: list[int],
    last_pos: int,
):
    """Like score_wk_cf but block an explicit key list (not named mode)."""
    from run_visual_counterfact_block_last_to_object import block_last_to_keys
    from run_visual_counterfact_lowrank_steer import answer_forms
    import torch.nn.functional as F

    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    tok = processor.tokenizer
    with block_last_to_keys(key_positions, last_pos):
        out = model(**inputs, use_cache=True)
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)

    def score_form_joint(form_ids: list[int]) -> float:
        joint = float(lp0[form_ids[0]].item())
        if len(form_ids) == 1:
            return joint
        with block_last_to_keys(key_positions, last_pos):
            pre = model(**inputs, use_cache=True)
        past = pre.past_key_values
        del pre
        for j, tid in enumerate(form_ids[:-1]):
            step = model(
                input_ids=torch.tensor([[tid]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values
            dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
            joint += float(dist[form_ids[j + 1]].item())
            del step
        return joint

    def score_one(answer: str):
        best = None
        for form, fids in answer_forms(tok, answer):
            joint = score_form_joint(fids)
            row = {"form": form, "logprob": joint}
            if best is None or row["logprob"] > best["logprob"]:
                best = row
        return best

    wk_scores = [score_one(a) for a in wk_answers]
    if len(wk_scores) == 1:
        wk = wk_scores[0]
    else:
        vals = torch.tensor([s["logprob"] for s in wk_scores], dtype=torch.float64)
        wk = {"logprob": float(torch.logsumexp(vals, dim=0).item())}
    cf = score_one(cf_answer)
    del out
    return {
        "wk_logprob": wk["logprob"],
        "cf_logprob": cf["logprob"],
        "margin": cf["logprob"] - wk["logprob"],
        "wk_ok": wk["logprob"] > cf["logprob"],
    }


def make_summary(by_role, by_tok):
    def pack(d, min_n=1):
        out = []
        for k, vals in d.items():
            if len(vals) < min_n:
                continue
            a = np.asarray(vals, dtype=np.float64)
            out.append(
                {
                    "key": k,
                    "n": int(a.size),
                    "mean_delta": float(a.mean()),
                    "p95": float(np.percentile(a, 95)),
                    "median": float(np.median(a)),
                }
            )
        out.sort(key=lambda x: -x["mean_delta"])
        return out

    role_rows = [
        {
            "role": x["key"],
            "n": x["n"],
            "mean_delta": x["mean_delta"],
            "p95": x["p95"],
            "median": x["median"],
        }
        for x in pack(by_role)
    ]
    tok_rows = [
        {
            "token": x["key"],
            "n": x["n"],
            "mean_delta": x["mean_delta"],
            "p95": x["p95"],
            "median": x["median"],
        }
        for x in pack(by_tok, min_n=5)
    ][:30]
    return {"by_role": role_rows, "by_token_top": tok_rows}


if __name__ == "__main__":
    main()
