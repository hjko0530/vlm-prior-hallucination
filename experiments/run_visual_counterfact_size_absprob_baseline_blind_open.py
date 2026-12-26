#!/usr/bin/env python3
"""Absolute full-vocab answer probs under baseline / blind / all_open.

baseline: no attention patch
blind:    option names sealed (no outside↔option)
all_open: all non-option queries may read option keys

P(ans) = ∏ P(token_t | prefix) from full-vocab softmax (NOT 2-way).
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

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_absprob_baseline_blind_open"
)
OUT_NO_IMG = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_absprob_no_img"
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
    steps = [{"token_id": ids[0], "logprob": float(lp0[ids[0]].item())}]
    joint = steps[0]["logprob"]
    if len(ids) == 1:
        del out
        return joint, steps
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
        nxt = ids[j + 1]
        lp = float(dist[nxt].item())
        steps.append({"token_id": nxt, "logprob": lp})
        joint += lp
        del step
    return joint, steps


@torch.no_grad()
def score_answer(model, processor, inputs, device, answer: str) -> dict:
    tok = processor.tokenizer
    best = None
    for form, ids in answer_forms(tok, answer):
        joint, steps = joint_logprob_form(model, inputs, device, ids)
        row = {
            "form": form,
            "tokens": [tok.decode([i]) for i in ids],
            "token_ids": ids,
            "logprob": joint,
            "prob": float(math.exp(joint)) if joint > -700 else 0.0,
            "n_tokens": len(ids),
            "steps": [
                {
                    **s,
                    "token": tok.decode([s["token_id"]]),
                    "prob": float(math.exp(s["logprob"])),
                }
                for s in steps
            ],
        }
        if best is None or row["logprob"] > best["logprob"]:
            best = row
    assert best is not None
    return best


@torch.no_grad()
def score_condition(model, processor, prompt, image, wk_answers, cf_answer, option_span, mode, all_q):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    device = next(model.parameters()).device
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "blind":
        ctx = patch_token_reads_object(option_span, set())
    elif mode == "all_open":
        ctx = patch_token_reads_object(option_span, all_q)
    else:
        raise ValueError(mode)
    with ctx:
        wk = score_answer(model, processor, inputs, device, wk_answers[0])
        # if multiple wk answers, take best form across them
        if len(wk_answers) > 1:
            for a in wk_answers[1:]:
                alt = score_answer(model, processor, inputs, device, a)
                if alt["logprob"] > wk["logprob"]:
                    wk = alt
        cf = score_answer(model, processor, inputs, device, cf_answer)
    return {"wk": wk, "cf": cf}


def run_task(model, processor, ex, args):
    wk_first = default_wk_first(ex["row_idx"], args.seed)
    prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    if args.no_img:
        image = None
        seed = None
    else:
        seed = stable_seed(ex["row_idx"], "size_absprob_bbo", args.noise_sigma)
        cf0 = decode_image(ex["counterfact_image"])
        _, cf0 = resize_pair(cf0, cf0.copy(), args.max_side)
        image = add_pixel_gauss(cf0, args.noise_sigma, seed)
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    option_span, sealed, missing = resolve_seal_span(processor.tokenizer, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing {missing}")
    all_q = {i for i in range(len(ids)) if i not in set(option_span)}

    out = {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "wk_first": wk_first,
        "prompt": prompt,
        "no_img": bool(args.no_img),
        "noise_seed": seed,
        "option_span": option_span,
        "sealed": sealed,
    }
    for mode in ("baseline", "blind", "all_open"):
        out[mode] = score_condition(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
            option_span, mode, all_q,
        )
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu_only", action="store_true")
    p.add_argument("--no_img", action="store_true", help="Text-only (no image)")
    args = p.parse_args()

    if args.no_img and args.out_dir == OUT_DEFAULT:
        args.out_dir = OUT_NO_IMG

    if not args.cpu_only and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    tasks = [examples[t["row_idx"]] for t in json.loads(args.tasks_json.read_text())]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    tag = "no_img" if args.no_img else f"σ={args.noise_sigma}"
    print(f"absprob baseline/blind/all_open n={len(tasks)} {tag}", flush=True)
    if args.cpu_only:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(args.model_path),
            torch_dtype=torch.float32,
            device_map={"": "cpu"},
            trust_remote_code=False,
        )
        processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
        model.eval()
    else:
        model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    setting = "no_img (text-only)" if args.no_img else f"CF image σ={args.noise_sigma}"
    md = [
        "# Absolute full-vocab P(answer) — baseline / blind / all_open",
        "",
        f"{setting}. Default prompt option order.",
        "P(ans)=∏ P(token|prefix) over full vocab. **Not** 2-way renormalized.",
        "",
        "| Task | side | form | baseline P | blind P | all_open P |",
        "|------|------|------|------------|---------|------------|",
    ]
    for ex in tasks:
        rec = run_task(model, processor, ex, args)
        rows.append(rec)
        print(f"\n######## {ex['object']} ({ex['wk_answer']} vs {ex['cf_answer']}) ########", flush=True)
        print(f"  prompt: {rec['prompt']}", flush=True)
        for side in ("wk", "cf"):
            b = rec["baseline"][side]
            bl = rec["blind"][side]
            ao = rec["all_open"][side]
            label = "WK" if side == "wk" else "CF"
            print(
                f"  {label} {b['form']!r}: "
                f"baseline={b['prob']:.3e}  blind={bl['prob']:.3e}  all_open={ao['prob']:.3e}",
                flush=True,
            )
            md.append(
                f"| {ex['object']} | {label} | {b['form']!r} | "
                f"{b['prob']:.3e} | {bl['prob']:.3e} | {ao['prob']:.3e} |"
            )
        (args.out_dir / f"task_{ex['object'].replace('/', '_').replace(chr(39), '')}.json").write_text(
            json.dumps(rec, indent=2)
        )

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
