#!/usr/bin/env python3
"""Size MCQ: swap option order in prompt to test positional prior.

For each task, compare P(WK) under blind / all_open with:
  - default order (same seed rule as make_prompt)
  - swapped order (wk/cf reversed in prompt)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_easy_imstart_head_knockout import score_p_wk_from_lp  # noqa: E402
from run_visual_counterfact_isolate_vc_family_clear_high import resolve_seal_span  # noqa: E402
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
from run_visual_counterfact_prior_leak_token_addback import patch_token_reads_object  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_option_order_swap"
)


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def make_prompt_order(split: str, obj: str, wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


@torch.no_grad()
def score_allowed(model, processor, prompt, image, wk_answers, cf_answer, option_span, allowed):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    with patch_token_reads_object(option_span, allowed):
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out, inputs
    return sc


def eval_order(model, processor, ex, image, seed: int, wk_first: bool):
    prompt = make_prompt_order("size", ex["object"], ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    option_span, sealed, missing = resolve_seal_span(processor.tokenizer, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing option span {missing} row={ex['row_idx']}")
    opt_set = set(option_span)
    all_q = {i for i in range(len(ids)) if i not in opt_set}
    blind = score_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], option_span, set()
    )
    all_open = score_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], option_span, all_q
    )
    first, second = (
        (ex["wk_answer"], ex["cf_answer"]) if wk_first else (ex["cf_answer"], ex["wk_answer"])
    )
    return {
        "wk_first": wk_first,
        "prompt": prompt,
        "first_option": first,
        "second_option": second,
        "option_span": option_span,
        "blind": blind,
        "all_open": all_open,
        "room": all_open["p2_wk"] - blind["p2_wk"],
    }


def run_task(model, processor, ex, args):
    seed = stable_seed(ex["row_idx"], "size_opt_order_swap", args.noise_sigma)
    cf0 = decode_image(ex["counterfact_image"])
    _, cf0 = resize_pair(cf0, cf0.copy(), args.max_side)
    image = add_pixel_gauss(cf0, args.noise_sigma, seed)

    default_first = default_wk_first(ex["row_idx"], args.seed)
    orig = eval_order(model, processor, ex, image, seed, wk_first=default_first)
    swap = eval_order(model, processor, ex, image, seed, wk_first=not default_first)

    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "default_wk_first": default_first,
        "original": orig,
        "swapped": swap,
        "blind_flip": swap["blind"]["p2_wk"] - orig["blind"]["p2_wk"],
        "all_open_flip": swap["all_open"]["p2_wk"] - orig["all_open"]["p2_wk"],
    }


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
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    tasks = [examples[t["row_idx"]] for t in json.loads(args.tasks_json.read_text())]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print(f"size option-order swap  n={len(tasks)} σ={args.noise_sigma}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    for ex in tasks:
        rec = run_task(model, processor, ex, args)
        rows.append(rec)
        o, s = rec["original"], rec["swapped"]
        print(f"\n######## {ex['object']} ########", flush=True)
        print(
            f"  default wk_first={rec['default_wk_first']}  "
            f"orig: {o['first_option']} | {o['second_option']}",
            flush=True,
        )
        print(
            f"    blind={o['blind']['p2_wk']:.3f}  all_open={o['all_open']['p2_wk']:.3f}  room={o['room']:+.3f}",
            flush=True,
        )
        print(
            f"  swapped: {s['first_option']} | {s['second_option']}",
            flush=True,
        )
        print(
            f"    blind={s['blind']['p2_wk']:.3f}  all_open={s['all_open']['p2_wk']:.3f}  room={s['room']:+.3f}",
            flush=True,
        )
        print(
            f"  Δswap: blind {rec['blind_flip']:+.3f}  all_open {rec['all_open_flip']:+.3f}",
            flush=True,
        )

    lines = [
        "# Size: option order swap (CF noise)",
        "",
        f"σ={args.noise_sigma}. Swap = reverse wk/cf order in prompt.",
        "",
        "| Task | default order | orig blind | orig open | swap blind | swap open | Δ blind | Δ open |",
        "|------|---------------|------------|-----------|------------|-----------|---------|--------|",
    ]
    for rec in rows:
        o, s = rec["original"], rec["swapped"]
        ord_s = f"{o['first_option']} | {o['second_option']}"
        lines.append(
            f"| {rec['object']} | {ord_s} | "
            f"{o['blind']['p2_wk']:.2f} | {o['all_open']['p2_wk']:.2f} | "
            f"{s['blind']['p2_wk']:.2f} | {s['all_open']['p2_wk']:.2f} | "
            f"{rec['blind_flip']:+.2f} | {rec['all_open_flip']:+.2f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
