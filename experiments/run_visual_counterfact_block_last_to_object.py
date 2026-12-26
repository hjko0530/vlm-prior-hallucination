#!/usr/bin/env python3
"""Block last-token → object attention on Gauss480 / no_img (VC color).

Hypothesis
----------
Without usable pixels, WK color comes from text prior routed via
last-token attending to the object span. Zeroing that path (all layers,
all heads; renorm remaining mass) should reduce WK preference.

Configs
-------
- baseline
- block_last_to_object   (main)
- block_last_to_color    (control: literal "color"/"Color" tokens)
- block_last_to_look     (control: "Look"/"carefully" span — unrelated words)

Prompt (unchanged):
  Look at the image carefully. What color is this {object}? Answer with one color word.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    decode_image,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_block_last_to_object_gauss_noimg"
)
SIGMA_PURE = 480.0
MAX_SIDE = 768
_ORIG_EAGER = qwen_vl.eager_attention_forward


def find_subseq(hay: list[int], needle: list[int]) -> list[int]:
    if not needle or len(needle) > len(hay):
        return []
    for i in range(len(hay) - len(needle) + 1):
        if hay[i : i + len(needle)] == needle:
            return list(range(i, i + len(needle)))
    return []


def name_match_variants(text: str) -> list[str]:
    """String forms to try when locating an object name in tokenized prompt.

    Handles dataset/prompt mismatches like ``jack-o'-lantern`` vs ``jacko'lantern``
    and ``ping-pong balls`` vs ``pingpong balls``.
    """
    cleaned = (
        text.replace("_", " ")
        .replace("(", " ")
        .replace(")", " ")
    )
    cleaned = " ".join(cleaned.split())
    no_hyphen = cleaned.replace("-", "")
    hyphens_as_space = " ".join(cleaned.replace("-", " ").split())
    candidates = [
        text,
        " " + text,
        text.lower(),
        " " + text.lower(),
        cleaned,
        " " + cleaned,
        cleaned.lower(),
        " " + cleaned.lower(),
        no_hyphen,
        " " + no_hyphen,
        no_hyphen.lower(),
        " " + no_hyphen.lower(),
        hyphens_as_space,
        " " + hyphens_as_space,
        hyphens_as_space.lower(),
        " " + hyphens_as_space.lower(),
    ]
    # last word only as last resort (after full / dehyphen forms)
    parts = hyphens_as_space.split()
    if len(parts) >= 2:
        candidates += [parts[-1], " " + parts[-1]]

    out: list[str] = []
    for v in candidates:
        if v.strip() and v not in out:
            out.append(v)
    return out


def find_token_span(tokenizer, input_ids: list[int], text: str) -> list[int]:
    """Find span for `text` in input_ids; try a few tokenization variants."""
    best: list[int] = []
    for v in name_match_variants(text):
        ids = tokenizer.encode(v, add_special_tokens=False)
        hit = find_subseq(input_ids, ids)
        # Prefer longest match so dehyphenated full names beat last-word-only.
        if hit and len(hit) > len(best):
            best = hit
    return best


def find_all_subseq(hay: list[int], needle: list[int]) -> list[int]:
    out = []
    if not needle:
        return out
    i = 0
    while i <= len(hay) - len(needle):
        if hay[i : i + len(needle)] == needle:
            out.extend(range(i, i + len(needle)))
            i += len(needle)
        else:
            i += 1
    return out


def resolve_block_indices(
    tokenizer, input_ids: list[int], obj: str, mode: str
) -> list[int]:
    if mode == "object":
        hit = find_token_span(tokenizer, input_ids, obj)
        if not hit:
            # try without spaces quirks
            hit = find_token_span(tokenizer, input_ids, obj.replace(" ", ""))
        return hit
    if mode == "color":
        idxs = []
        for form in (" color", "color", " Color", "Color"):
            ids = tokenizer.encode(form, add_special_tokens=False)
            idxs.extend(find_all_subseq(input_ids, ids))
        return sorted(set(idxs))
    if mode == "look":
        idxs = []
        for phrase in ("Look at the image carefully", " carefully", "Look"):
            hit = find_token_span(tokenizer, input_ids, phrase)
            idxs.extend(hit)
        return sorted(set(idxs))
    raise ValueError(mode)


@contextmanager
def block_last_to_keys(key_positions: list[int], last_pos: int, renormalize: bool = True):
    """Patch eager attention: zero a[last, key] for all heads/layers; optional renorm."""
    if not key_positions:
        yield
        return
    key_idx = torch.tensor(key_positions, dtype=torch.long)

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        # mask before softmax (= hard block)
        neg = torch.finfo(attn_weights.dtype).min
        # query/key may be shorter under cache; only apply when last_pos in range
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        if last_pos < q_len:
            valid = key_idx[(key_idx >= 0) & (key_idx < k_len)]
            if valid.numel():
                attn_weights = attn_weights.clone()
                attn_weights[:, :, last_pos, valid.to(attn_weights.device)] = neg
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        if renormalize and last_pos < attn_weights.shape[-2]:
            # softmax already renorms after -inf mask; keep flag for clarity
            pass
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG_EAGER


@torch.no_grad()
def score_wk_cf(model, processor, image, prompt, wk_answers, cf_answer, block_mode=None, obj=None):
    """Same joint logprob scoring as score_answers, optional last→span block on prefill."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    tok = processor.tokenizer
    ids = inputs["input_ids"][0].tolist()
    last_pos = len(ids) - 1
    block_idx: list[int] = []
    if block_mode:
        block_idx = resolve_block_indices(tok, ids, obj or "", block_mode)
        if not block_idx:
            return {"error": f"span_not_found:{block_mode}", "block_idx": []}

    ctx = (
        block_last_to_keys(block_idx, last_pos)
        if block_mode
        else contextlib_null()
    )
    with ctx:
        out = model(**inputs, use_cache=True)
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)

    def score_form_joint(form_ids: list[int]) -> float:
        joint = float(lp0[form_ids[0]].item())
        if len(form_ids) == 1:
            return joint
        with (
            block_last_to_keys(block_idx, last_pos)
            if block_mode
            else contextlib_null()
        ):
            pre = model(**inputs, use_cache=True)
        past = pre.past_key_values
        del pre
        # continuation tokens: do NOT re-apply block on single-token steps
        # (q_len=1, last_pos mismatch). Prefill already wrote blocked KV.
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
        wk = {
            "form": [s["form"] for s in wk_scores],
            "logprob": float(torch.logsumexp(vals, dim=0).item()),
        }
    cf = score_one(cf_answer)
    del out
    return {
        "wk_logprob": wk["logprob"],
        "cf_logprob": cf["logprob"],
        "margin": cf["logprob"] - wk["logprob"],  # >0 favors CF
        "wk_ok": wk["logprob"] > cf["logprob"],
        "block_idx": block_idx,
        "n_block": len(block_idx),
        "last_pos": last_pos,
    }


@contextmanager
def contextlib_null():
    yield


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--limit", type=int, default=0, help="Optional hard cap after frac")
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
                "prompt": "Look at the image carefully. What color is this {object}? Answer with one color word.",
                "settings": ["gauss480", "no_img"],
                "configs": [
                    "baseline",
                    "block_last_to_object",
                    "block_last_to_color",
                    "block_last_to_look",
                ],
                "n": len(examples),
                "frac": args.frac,
                "intervention": "eager attn: a[last, span]=-inf before softmax (all layers/heads)",
            },
            indent=2,
        )
    )

    print(f"block last→object on gauss/no_img  n={len(examples)}", flush=True)
    model, processor = load_model(args.model_path)
    # force eager path for our patch
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    jsonl = args.out_dir / "pair_results.jsonl"
    rows = []
    t0 = time.time()
    configs = [
        ("baseline", None),
        ("block_last_to_object", "object"),
        ("block_last_to_color", "color"),
        ("block_last_to_look", "look"),
    ]
    settings = ("gauss480", "no_img")

    with jsonl.open("w") as fout:
        for i, ex in enumerate(examples):
            wk_img = decode_image(ex["original_image"])
            cf_img = decode_image(ex["counterfact_image"])
            wk_img, cf_img = resize_pair(wk_img, cf_img, args.max_side)
            gauss = pure_gauss_image(
                wk_img.size,
                sigma=args.sigma_pure,
                seed=stable_seed(ex["row_idx"], "gauss480"),
            )
            images = {"gauss480": gauss, "no_img": None}
            prompt = make_prompt(
                "color", ex["object"], ex["wk_answer"], ex["cf_answer"], ex["row_idx"], args.seed
            )
            for setting in settings:
                for cfg_name, mode in configs:
                    sc = score_wk_cf(
                        model,
                        processor,
                        images[setting],
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        block_mode=mode,
                        obj=ex["object"],
                    )
                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
                        "setting": setting,
                        "config": cfg_name,
                        **sc,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)
            # progress on baseline gauss
            g = next(
                r
                for r in rows[::-1]
                if r["setting"] == "gauss480" and r["config"] == "baseline"
            )
            b = next(
                r
                for r in rows[::-1]
                if r["setting"] == "gauss480" and r["config"] == "block_last_to_object"
            )
            print(
                f"  [{i+1}/{len(examples)}] {ex['object'][:28]:28s} "
                f"g480 base WK={g['wk_ok']} m={g['margin']:+.2f} | "
                f"block_obj WK={b.get('wk_ok')} m={b.get('margin', float('nan')):+.2f} "
                f"n_tok={b.get('n_block')} t={time.time()-t0:.0f}s",
                flush=True,
            )

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows: list[dict], out_dir: Path) -> None:
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        if r.get("error"):
            continue
        by[(r["setting"], r["config"])].append(r)
    summary = []
    for (setting, cfg), rs in sorted(by.items()):
        summary.append(
            {
                "setting": setting,
                "config": cfg,
                "n": len(rs),
                "wk_rate": float(np.mean([r["wk_ok"] for r in rs])),
                "mean_margin_cf_minus_wk": float(np.mean([r["margin"] for r in rs])),
                "mean_n_block": float(np.mean([r.get("n_block", 0) for r in rs])),
            }
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY (wk_rate = P(prefer WK color)) ===", flush=True)
    for s in summary:
        print(
            f"  {s['setting']:10s} {s['config']:24s}  "
            f"WK={s['wk_rate']:.3f}  mean_margin={s['mean_margin_cf_minus_wk']:+.2f}  "
            f"n_block≈{s['mean_n_block']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
