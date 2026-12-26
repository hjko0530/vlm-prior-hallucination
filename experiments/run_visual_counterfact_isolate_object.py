#!/usr/bin/env python3
"""Isolate object span from the rest of the sequence (bidirectional).

Story under test
----------------
Prior path: object sees "color" query → MLP writes red into object residual →
last reads object. If we cut BOTH directions:

  (A) object → any non-object key   : object cannot see the color question
  (B) any non-object → object key   : object cannot leak into other residuals;
                                      last cannot read object either

Object tokens may still attend within the object span (multi-token name).

Also run one-way controls to see which edge matters more.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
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
    / "visual_counterfact_isolate_object_bidirectional"
)
_ORIG_EAGER = qwen_vl.eager_attention_forward


@contextmanager
def patch_object_attention(object_positions: list[int], mode: str):
    """mode:
      bidirectional | object_reads_out | outside_reads_object
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)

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
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        if mode in ("bidirectional", "object_reads_out") and obj_q.numel():
            # object queries cannot attend outside object keys
            # build mask over keys: True = keep
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            # for each object query, set non-keep keys to -inf
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if mode in ("bidirectional", "outside_reads_object") and obj_k.numel():
            # non-object queries cannot attend to object keys
            obj_set = set(obj_q.tolist())
            non_obj_q = torch.tensor(
                [i for i in range(q_len) if i not in obj_set],
                dtype=torch.long,
                device=attn_weights.device,
            )
            if non_obj_q.numel():
                attn_weights[:, :, non_obj_q[:, None], obj_k[None, :]] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG_EAGER


@torch.no_grad()
def score(model, processor, image, prompt, wk_answers, cf_answer, obj_span, mode):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    tok = processor.tokenizer
    ctx = (
        patch_object_attention(obj_span, mode)
        if mode != "baseline"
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
            patch_object_attention(obj_span, mode)
            if mode != "baseline"
            else contextlib_null()
        ):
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
    margin = cf["logprob"] - wk["logprob"]
    return {
        "wk_logprob": wk["logprob"],
        "cf_logprob": cf["logprob"],
        "margin": margin,
        "wk_ok": wk["logprob"] > cf["logprob"],
        "p2_wk": float(1.0 / (1.0 + np.exp(margin))),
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
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--settings", nargs="+", default=["no_img", "gauss480"])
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

    configs = [
        "baseline",
        "bidirectional",  # full isolation
        "object_reads_out",  # object cannot see color/query
        "outside_reads_object",  # nothing (incl last) can read object
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n": len(examples),
                "frac": args.frac,
                "settings": args.settings,
                "configs": configs,
                "note": "object span isolated; within-span attention kept",
            },
            indent=2,
        )
    )

    print(
        f"isolate object bidirectional n={len(examples)} settings={args.settings}",
        flush=True,
    )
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
                # resolve object span on this setting's tokenization
                inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
                ids = inputs["input_ids"][0].tolist()
                obj_span = find_token_span(tok, ids, ex["object"])
                if not obj_span:
                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "setting": setting,
                        "error": "object_span_not_found",
                    }
                    fout.write(json.dumps(rec) + "\n")
                    continue

                for cfg in configs:
                    sc = score(
                        model,
                        processor,
                        image,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        obj_span,
                        mode=cfg,
                    )
                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
                        "setting": setting,
                        "config": cfg,
                        "obj_span": obj_span,
                        "n_obj_tok": len(obj_span),
                        **sc,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)

            # progress line on no_img if present
            subset = [
                r
                for r in rows
                if r.get("row_idx") == ex["row_idx"] and r.get("setting") == args.settings[0]
            ]
            by = {r["config"]: r for r in subset if "config" in r}
            if "baseline" in by and "bidirectional" in by:
                b, d = by["baseline"], by["bidirectional"]
                print(
                    f"  [{i+1}/{len(examples)}] {ex['object'][:26]:26s} "
                    f"{args.settings[0]} base P(WK)={b['p2_wk']:.3f} m={b['margin']:+.2f} | "
                    f"bidi P(WK)={d['p2_wk']:.3f} m={d['margin']:+.2f} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, out_dir: Path):
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        if r.get("error") or "config" not in r:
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
                "mean_p2_wk": float(np.mean([r["p2_wk"] for r in rs])),
                "mean_margin": float(np.mean([r["margin"] for r in rs])),
            }
        )
    # paired deltas vs baseline
    paired = defaultdict(dict)
    for r in rows:
        if r.get("error") or "config" not in r:
            continue
        paired[(r["setting"], r["row_idx"])][r["config"]] = r
    deltas = defaultdict(list)
    for (setting, rid), d in paired.items():
        if "baseline" not in d:
            continue
        b = d["baseline"]
        for cfg, r in d.items():
            if cfg == "baseline":
                continue
            deltas[(setting, cfg)].append(
                {
                    "d_margin": r["margin"] - b["margin"],
                    "d_p2_wk": r["p2_wk"] - b["p2_wk"],
                    "flip_off": bool(b["wk_ok"] and not r["wk_ok"]),
                }
            )
    delta_sum = []
    for (setting, cfg), xs in sorted(deltas.items()):
        delta_sum.append(
            {
                "setting": setting,
                "config": cfg,
                "n": len(xs),
                "mean_d_margin": float(np.mean([x["d_margin"] for x in xs])),
                "mean_d_p2_wk": float(np.mean([x["d_p2_wk"] for x in xs])),
                "n_flip_wk_off": int(sum(x["flip_off"] for x in xs)),
            }
        )
    out = {"by_config": summary, "vs_baseline": delta_sum}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== WK rate / mean P2(WK) ===", flush=True)
    for s in summary:
        print(
            f"  {s['setting']:10s} {s['config']:22s}  "
            f"WK={s['wk_rate']:.3f}  P2={s['mean_p2_wk']:.3f}  m={s['mean_margin']:+.2f}",
            flush=True,
        )
    print("\n=== vs baseline ===", flush=True)
    for s in delta_sum:
        print(
            f"  {s['setting']:10s} {s['config']:22s}  "
            f"Δm={s['mean_d_margin']:+.2f}  ΔP2={s['mean_d_p2_wk']*100:+.1f}pp  "
            f"flips={s['n_flip_wk_off']}/{s['n']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
