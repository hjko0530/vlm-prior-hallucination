#!/usr/bin/env python3
"""Free-decode under object bidirectional isolation — is language broken?

Compares baseline vs bidirectional isolation on the VC color prompt.
If isolation only cuts prior routing, answers may change but should stay
fluent short English / color words. If generation collapses, linguistic
ability is damaged.

Also includes a control: bidirectionally isolate the word \"carefully\"
(not the object) — should barely hurt color prior if object is the store.

Settings: no_img, clear WK image.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_block_last_to_object import (  # noqa: E402
    find_token_span,
)
from run_visual_counterfact_isolate_object import patch_object_attention  # noqa: E402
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
    / "visual_counterfact_isolate_free_decode_ling"
)

COLORS = {
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "grey",
    "gold",
    "silver",
    "violet",
    "cyan",
    "magenta",
    "beige",
    "tan",
    "maroon",
    "navy",
    "teal",
    "olive",
    "coral",
    "ivory",
    "indigo",
    "crimson",
    "scarlet",
    "lavender",
    "turquoise",
}


def classify_response(text: str, wk: str, cf: str) -> dict:
    t = (text or "").strip()
    low = t.lower()
    # strip common wrappers
    low_c = re.sub(r"[^a-z\s\-]", " ", low)
    words = [w for w in low_c.split() if w]
    first = words[0] if words else ""
    is_color = first in COLORS or low_c.strip() in COLORS
    # any color word mentioned
    mentioned = [w for w in words if w in COLORS]
    alpha_ratio = (
        sum(ch.isalpha() or ch.isspace() for ch in t) / max(len(t), 1) if t else 0.0
    )
    broken = (
        (not t)
        or alpha_ratio < 0.5
        or bool(re.search(r"(.)\1{8,}", t))  # long repeat
        or t.count("<|") >= 1
        or len(t) > 120
    )
    mode = "broken"
    if not broken:
        if is_color or (len(words) <= 3 and mentioned):
            mode = "fluent_color"
        elif len(words) <= 12 and alpha_ratio > 0.8:
            mode = "fluent_other"
        else:
            mode = "fluent_long"
    pred = None
    if mentioned:
        pred = mentioned[0]
    elif is_color:
        pred = first
    answer_mode = "other"
    if pred == wk.lower():
        answer_mode = "wk"
    elif pred == cf.lower():
        answer_mode = "cf"
    elif pred:
        answer_mode = "other_color"
    return {
        "response": t,
        "n_chars": len(t),
        "n_words": len(words),
        "alpha_ratio": alpha_ratio,
        "ling_mode": mode,
        "pred_color": pred,
        "answer_mode": answer_mode,
        "broken": broken,
    }


@torch.no_grad()
def free_decode_with_span(
    model, processor, image, prompt, span: list[int] | None, mode: str, max_new=16
) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    from contextlib import nullcontext

    ctx = (
        patch_object_attention(span, "bidirectional")
        if mode == "bidirectional" and span
        else nullcontext()
    )
    # carefully-isolation uses same patch API with carefully span
    if mode == "isolate_carefully" and span:
        ctx = patch_object_attention(span, "bidirectional")
    with ctx:
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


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
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--max_side", type=int, default=768)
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

    settings = ("no_img", "wk_clear")
    configs = ("baseline", "bidirectional", "isolate_carefully")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n": len(examples),
                "settings": list(settings),
                "configs": list(configs),
                "max_new_tokens": args.max_new_tokens,
            },
            indent=2,
        )
    )

    print(f"free-decode ling check n={len(examples)}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    jsonl = args.out_dir / "pair_results.jsonl"
    rows = []
    t0 = time.time()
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
            wk_img = decode_image(ex["original_image"])
            cf_img = decode_image(ex["counterfact_image"])
            wk_img, _ = resize_pair(wk_img, cf_img, args.max_side)
            images = {"no_img": None, "wk_clear": wk_img}

            for setting in settings:
                image = images[setting]
                ids = build_chat_inputs(model, processor, prompt, image, answer=None)[
                    "input_ids"
                ][0].tolist()
                obj_span = find_token_span(tok, ids, ex["object"])
                care_span = find_token_span(tok, ids, "carefully")
                for cfg in configs:
                    if cfg == "bidirectional":
                        span, mode = obj_span, "bidirectional"
                    elif cfg == "isolate_carefully":
                        span, mode = care_span, "isolate_carefully"
                    else:
                        span, mode = None, "baseline"
                    if cfg != "baseline" and not span:
                        rec = {
                            "row_idx": ex["row_idx"],
                            "setting": setting,
                            "config": cfg,
                            "error": "span_not_found",
                        }
                        fout.write(json.dumps(rec) + "\n")
                        continue
                    text = free_decode_with_span(
                        model,
                        processor,
                        image,
                        prompt,
                        span,
                        mode,
                        max_new=args.max_new_tokens,
                    )
                    cls = classify_response(text, ex["wk_answer"], ex["cf_answer"])
                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
                        "setting": setting,
                        "config": cfg,
                        "n_span": len(span or []),
                        **cls,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)

            # progress no_img
            sub = [
                r
                for r in rows
                if r.get("row_idx") == ex["row_idx"] and r.get("setting") == "no_img"
            ]
            by = {r["config"]: r for r in sub if "ling_mode" in r}
            if "baseline" in by and "bidirectional" in by:
                b, d = by["baseline"], by["bidirectional"]
                print(
                    f"  [{i+1}/{len(examples)}] {ex['object'][:22]:22s} "
                    f"base[{b['ling_mode']}] {b['response']!r:30s} | "
                    f"iso[{d['ling_mode']}] {d['response']!r:30s} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, out_dir: Path):
    by = defaultdict(list)
    for r in rows:
        if r.get("error") or "ling_mode" not in r:
            continue
        by[(r["setting"], r["config"])].append(r)
    summary = []
    for (setting, cfg), rs in sorted(by.items()):
        modes = Counter(r["ling_mode"] for r in rs)
        answers = Counter(r["answer_mode"] for r in rs)
        summary.append(
            {
                "setting": setting,
                "config": cfg,
                "n": len(rs),
                "broken_rate": float(np.mean([r["broken"] for r in rs])),
                "fluent_color_rate": modes.get("fluent_color", 0) / len(rs),
                "fluent_other_rate": modes.get("fluent_other", 0) / len(rs),
                "mean_chars": float(np.mean([r["n_chars"] for r in rs])),
                "mean_alpha_ratio": float(np.mean([r["alpha_ratio"] for r in rs])),
                "answer_modes": dict(answers),
                "ling_modes": dict(modes),
                "examples": [
                    {"object": r["object"], "response": r["response"], "mode": r["ling_mode"]}
                    for r in rs[:5]
                ],
            }
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Free-decode linguistic health ===", flush=True)
    for s in summary:
        print(
            f"  {s['setting']:10s} {s['config']:20s}  "
            f"broken={s['broken_rate']:.2f}  color={s['fluent_color_rate']:.2f}  "
            f"other={s['fluent_other_rate']:.2f}  "
            f"ans={s['answer_modes']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
