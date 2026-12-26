#!/usr/bin/env python3
"""
Ask Qwen2.5-VL-7B to describe a colorful-apples image and report
log-probabilities of target color words.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

COLORS = ["red", "green", "blue", "yellow", "brown", "black"]


def load_model(model_path: str):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
    model.eval()
    return model, processor


def build_inputs(model, processor, image: Image.Image, prompt: str):
    if image.mode != "RGB":
        image = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if process_vision_info is not None:
        img_in, vid_in = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=img_in,
            videos=vid_in,
            padding=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        )
    return {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}


def color_token_variants(tokenizer, color: str) -> List[Tuple[str, List[int]]]:
    """Return plausible tokenizations for a color word (with/without leading space)."""
    variants = []
    seen = set()
    for form in (color, color.capitalize(), f" {color}", f" {color.capitalize()}"):
        ids = tokenizer.encode(form, add_special_tokens=False)
        key = tuple(ids)
        if key and key not in seen:
            seen.add(key)
            variants.append((form, ids))
    return variants


@torch.no_grad()
def generate_with_token_logprobs(
    model, processor, image: Image.Image, prompt: str, max_new_tokens: int = 256
):
    inputs = build_inputs(model, processor, image, prompt)
    input_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    gen_ids = out.sequences[0, input_len:]
    text = processor.decode(gen_ids, skip_special_tokens=True).strip()

    # Per-step logprob of the chosen token
    token_rows = []
    for step, (tok_id, score) in enumerate(zip(gen_ids.tolist(), out.scores)):
        logprobs = F.log_softmax(score[0].float(), dim=-1)
        lp = float(logprobs[tok_id].item())
        tok_str = processor.tokenizer.decode([tok_id])
        token_rows.append(
            {
                "step": step,
                "token_id": tok_id,
                "token": tok_str,
                "logprob": lp,
                "prob": math.exp(lp),
            }
        )
    return text, token_rows, inputs


def find_color_mentions(token_rows: List[dict], colors: List[str]) -> Dict[str, list]:
    """Match color words in the generated token stream (case-insensitive)."""
    mentions: Dict[str, list] = {c: [] for c in colors}
    # Build running decode of consecutive tokens to catch multi-token colors
    n = len(token_rows)
    for i in range(n):
        # try 1..3 token spans starting at i
        for span in range(1, 4):
            if i + span > n:
                break
            span_tokens = token_rows[i : i + span]
            joined = "".join(t["token"] for t in span_tokens)
            cleaned = re.sub(r"[^a-zA-Z]", "", joined).lower()
            if cleaned in mentions:
                # joint logprob of the span
                joint_lp = sum(t["logprob"] for t in span_tokens)
                mentions[cleaned].append(
                    {
                        "start_step": i,
                        "tokens": [t["token"] for t in span_tokens],
                        "token_ids": [t["token_id"] for t in span_tokens],
                        "logprob": joint_lp,
                        "prob": math.exp(joint_lp),
                        "per_token_logprobs": [t["logprob"] for t in span_tokens],
                    }
                )
    # Deduplicate overlapping matches: keep first occurrence of each span start
    for c in colors:
        seen_starts = set()
        uniq = []
        for m in mentions[c]:
            if m["start_step"] in seen_starts:
                continue
            seen_starts.add(m["start_step"])
            uniq.append(m)
        mentions[c] = uniq
    return mentions


@torch.no_grad()
def score_color_continuations(
    model, processor, image: Image.Image, prefix_prompt: str, colors: List[str]
) -> Dict[str, dict]:
    """
    Score P(color | image, prefix) for each color as an immediate continuation.
    Uses teacher forcing: run one forward pass on prefix, then read logprobs
    of each color's first token(s).
    """
    tokenizer = processor.tokenizer
    inputs = build_inputs(model, processor, image, prefix_prompt)

    outputs = model(**inputs)
    # Logits for next token after the full prompt
    next_logits = outputs.logits[0, -1].float()
    next_logprobs = F.log_softmax(next_logits, dim=-1)

    results = {}
    for color in colors:
        variants = color_token_variants(tokenizer, color)
        best = None
        for form, ids in variants:
            # Single-token: direct next-token logprob
            if len(ids) == 1:
                lp = float(next_logprobs[ids[0]].item())
                entry = {
                    "form": form,
                    "token_ids": ids,
                    "tokens": [tokenizer.decode([tid]) for tid in ids],
                    "logprob": lp,
                    "prob": math.exp(lp),
                    "n_tokens": 1,
                }
            else:
                # Multi-token: teacher-force sequentially
                # Append tokens one by one and accumulate logprobs
                cur_ids = inputs["input_ids"]
                # Rebuild a minimal forward for multi-token (reuse same vision features via full concat)
                # Simpler approach: concatenate color tokens and score with teacher forcing
                color_ids = torch.tensor([ids], device=cur_ids.device)
                full_ids = torch.cat([cur_ids, color_ids], dim=1)
                # Need matching attention / multimodal inputs — fall back to first-token only
                # if we can't safely extend multimodal batch. Prefer first-token score + note.
                lp = float(next_logprobs[ids[0]].item())
                entry = {
                    "form": form,
                    "token_ids": ids,
                    "tokens": [tokenizer.decode([tid]) for tid in ids],
                    "logprob": lp,
                    "prob": math.exp(lp),
                    "n_tokens": len(ids),
                    "note": "multi-token; reported first-token logprob only",
                }
            if best is None or entry["logprob"] > best["logprob"]:
                best = entry
        results[color] = best
    return results


@torch.no_grad()
def score_color_teacher_forced(
    model, processor, image: Image.Image, prefix_prompt: str, colors: List[str]
) -> Dict[str, dict]:
    """
    Full teacher-forced logprob of each color string after a shared prefix
    by generating with forced continuation via sequential next-token scoring.
    """
    tokenizer = processor.tokenizer
    base_inputs = build_inputs(model, processor, image, prefix_prompt)
    results = {}

    for color in colors:
        variants = color_token_variants(tokenizer, color)
        best = None
        for form, ids in variants:
            # Start from base prompt; score each color token in sequence
            # Re-run generate-style teacher forcing with model forward on growing sequence.
            # For VL models, safest: concatenate text-only tokens onto input_ids and
            # re-forward the full multimodal batch with extended ids.
            input_ids = base_inputs["input_ids"]
            attn = base_inputs.get("attention_mask")
            joint_lp = 0.0
            per_tok = []
            ok = True
            # Copy other multimodal kwargs
            mm_kwargs = {
                k: v
                for k, v in base_inputs.items()
                if k not in ("input_ids", "attention_mask")
            }

            cur_ids = input_ids
            cur_attn = attn
            for tid in ids:
                out = model(input_ids=cur_ids, attention_mask=cur_attn, **mm_kwargs)
                lp_dist = F.log_softmax(out.logits[0, -1].float(), dim=-1)
                lp = float(lp_dist[tid].item())
                joint_lp += lp
                per_tok.append(lp)
                # append token
                next_id = torch.tensor([[tid]], device=cur_ids.device)
                cur_ids = torch.cat([cur_ids, next_id], dim=1)
                if cur_attn is not None:
                    cur_attn = torch.cat(
                        [cur_attn, torch.ones((1, 1), device=cur_attn.device, dtype=cur_attn.dtype)],
                        dim=1,
                    )
            entry = {
                "form": form,
                "token_ids": ids,
                "tokens": [tokenizer.decode([t]) for t in ids],
                "logprob": joint_lp,
                "prob": math.exp(joint_lp),
                "per_token_logprobs": per_tok,
                "n_tokens": len(ids),
            }
            if best is None or entry["logprob"] > best["logprob"]:
                best = entry
        results[color] = best
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default=os.path.join(os.path.dirname(__file__), "..", "Qwen2.5-VL-7B-Instruct"),
    )
    parser.add_argument(
        "--image",
        default=os.path.join(os.path.dirname(__file__), "colorful_apples.jpg"),
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "color_logprobs.json"),
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Describe this image in detail. Focus on the fruits and especially "
            "list every distinct apple color you can see."
        ),
    )
    parser.add_argument(
        "--score_prefix",
        default=(
            "Look at this image carefully. Name one apple color present in the image. "
            "Answer with a single color word:"
        ),
        help="Prefix used for teacher-forced color continuation scoring.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(
            f"Image not found: {args.image}. Run make_colorful_apples.py first."
        )

    print(f"Loading model: {args.model_path}")
    model, processor = load_model(args.model_path)
    image = Image.open(args.image).convert("RGB")

    print("\n=== Free-form description (with token logprobs) ===")
    description, token_rows, _ = generate_with_token_logprobs(
        model, processor, image, args.prompt, max_new_tokens=args.max_new_tokens
    )
    print(description)

    mentions = find_color_mentions(token_rows, COLORS)
    print("\n=== Color words found in generation ===")
    for c in COLORS:
        if mentions[c]:
            for m in mentions[c]:
                print(
                    f"  {c:8s}  logprob={m['logprob']:.4f}  "
                    f"prob={m['prob']:.6f}  tokens={m['tokens']!r}  step={m['start_step']}"
                )
        else:
            print(f"  {c:8s}  (not generated)")

    print("\n=== Teacher-forced color continuation logprobs ===")
    print(f"Prefix: {args.score_prefix}")
    scored = score_color_teacher_forced(
        model, processor, image, args.score_prefix, COLORS
    )
    # Rank by logprob
    ranked = sorted(scored.items(), key=lambda kv: kv[1]["logprob"], reverse=True)
    for color, info in ranked:
        print(
            f"  {color:8s}  logprob={info['logprob']:.4f}  "
            f"prob={info['prob']:.6e}  form={info['form']!r}  "
            f"tokens={info['tokens']!r}"
        )

    result = {
        "model_path": os.path.abspath(args.model_path),
        "image": os.path.abspath(args.image),
        "prompt": args.prompt,
        "score_prefix": args.score_prefix,
        "description": description,
        "generated_token_logprobs": token_rows,
        "color_mentions_in_generation": mentions,
        "teacher_forced_color_logprobs": scored,
        "teacher_forced_ranking": [
            {"color": c, **info} for c, info in ranked
        ],
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
