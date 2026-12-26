#!/usr/bin/env python3
"""Outside→object open, object internal span attention blocked.

Question: if object tokens cannot mix within the name span (only per-token
embedding + left-context signal propagates layerwise), can outside tokens
still read WK prior from object keys?

Protocol (no_img, named prompt, easy oro tasks)
  baseline
  isolate_bidi          object↔rest blocked; within-span kept
  outside_open          all non-object→object; object→out blocked; within-span kept
  outside_open_no_obj_internal   same + block object_q→object_k within span
  outside_open_no_obj_internal_obj_reads_left  (alias: also allow object→left keys)

object→out always blocked (standard prior-leak setting).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)
from run_visual_counterfact_prior_leak_token_addback import (  # noqa: E402
    find_token_span,
    make_prompt,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_outside_open_block_object_internal"
)

_ORIG = qwen_vl.eager_attention_forward


@contextmanager
def patch_object_internal_control(
    object_positions: list[int],
    *,
    outside_reads_object: bool = True,
    object_reads_out: bool = False,
    internal_layers: set[int] | None = None,
    blocked_internal_heads: set[tuple[int, int]] | None = None,
):
    """Control object-internal span edges with optional per-layer / per-head mask.

    internal_layers:
      None  → object internal allowed on all layers (all heads unless blocked)
      set() → object internal blocked on all layers
      {0..n} → allowed only on those layers
    blocked_internal_heads: block object_q→object_k on (L,h) when internal allowed.
    """
    if not object_positions:
        yield
        return
    obj_t = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    blocked = blocked_internal_heads or set()

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        nH = attn_weights.shape[1]
        L = int(getattr(module, "layer_idx", -1))
        obj_q = obj_t[(obj_t >= 0) & (obj_t < q_len)].to(attn_weights.device)
        obj_k = obj_t[(obj_t >= 0) & (obj_t < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()
        obj_set = set(obj_q.tolist())

        if not object_reads_out and obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_q.numel() and obj_k.numel():
            allow_internal = internal_layers is None or L in internal_layers
            if not allow_internal:
                attn_weights[:, :, obj_q[:, None], obj_k[None, :]] = neg
            else:
                blocked_h = {h for (ell, h) in blocked if ell == L}
                for h in blocked_h:
                    if 0 <= h < nH:
                        attn_weights[:, h, obj_q[:, None], obj_k[None, :]] = neg

        if not outside_reads_object and obj_k.numel():
            for qi in range(q_len):
                if qi in obj_set:
                    continue
                attn_weights[:, :, qi, obj_k] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


@contextmanager
def patch_object_attention_modes(
    object_positions: list[int],
    *,
    outside_reads_object: bool,
    object_reads_out: bool,
    object_internal: bool,
):
    """Legacy wrapper."""
    with patch_object_internal_control(
        object_positions,
        outside_reads_object=outside_reads_object,
        object_reads_out=object_reads_out,
        internal_layers=None if object_internal else set(),
    ):
        yield


def score_p_wk_from_lp(lp, tok, wk_answers, cf_answer):
    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
            joint = float(lp[fids[0]].item())
            if best is None or joint > best:
                best = joint
        return float(best)

    wk_scores = [score_one(a) for a in wk_answers]
    if len(wk_scores) == 1:
        wk_lp = wk_scores[0]
    else:
        wk_lp = float(torch.logsumexp(torch.tensor(wk_scores, dtype=torch.float64), 0))
    cf_lp = score_one(cf_answer)
    margin = cf_lp - wk_lp
    return {
        "p2_wk": float(1.0 / (1.0 + np.exp(margin))),
        "margin": margin,
        "wk_ok": wk_lp > cf_lp,
    }


@torch.no_grad()
def run_score(model, processor, prompt, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return sc


def ctx_for(mode: str, span: list[int]):
    if mode == "baseline":
        return nullcontext()
    if mode == "isolate_bidi":
        return patch_object_attention_modes(
            span,
            outside_reads_object=False,
            object_reads_out=False,
            object_internal=True,
        )
    if mode == "outside_open":
        return patch_object_attention_modes(
            span,
            outside_reads_object=True,
            object_reads_out=False,
            object_internal=True,
        )
    if mode == "outside_open_no_obj_internal":
        return patch_object_attention_modes(
            span,
            outside_reads_object=True,
            object_reads_out=False,
            object_internal=False,
        )
    raise ValueError(mode)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    conditions = [
        "baseline",
        "isolate_bidi",
        "outside_open",
        "outside_open_no_obj_internal",
    ]
    (args.out_dir / "run_config.json").write_text(
        json.dumps({"conditions": conditions, "object_reads_out": False}, indent=2)
    )

    print(f"object-internal-off test n={len(tasks)}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"span missing {obj}")
            labels = [tok.decode([i]) for i in ids]
            span_toks = [labels[i] for i in span]

            print(
                f"\n######## {obj} span={span} tokens={span_toks!r} ########",
                flush=True,
            )
            scores = {}
            for c in conditions:
                scores[c] = run_score(
                    model, processor, prompt, ex["wk_answers"], ex["cf_answer"], ctx_for(c, span)
                )
                fout.write(
                    json.dumps(
                        {
                            "object": obj,
                            "condition": c,
                            "p2_wk": scores[c]["p2_wk"],
                            "span": span,
                        }
                    )
                    + "\n"
                )

            iso = scores["isolate_bidi"]["p2_wk"]
            oo = scores["outside_open"]["p2_wk"]
            ooni = scores["outside_open_no_obj_internal"]["p2_wk"]
            drop = scores["baseline"]["p2_wk"] - iso
            print(
                f"  base={scores['baseline']['p2_wk']:.3f} iso={iso:.3f} drop={drop:+.3f}",
                flush=True,
            )
            print(
                f"  outside_open={oo:.3f} (Δiso={oo-iso:+.3f} frac={(oo-iso)/drop if drop>1e-6 else 0:.2f})",
                flush=True,
            )
            print(
                f"  no_obj_internal={ooni:.3f} (Δiso={ooni-iso:+.3f} "
                f"Δvs_outside_open={ooni-oo:+.3f} "
                f"frac={(ooni-iso)/drop if drop>1e-6 else 0:.2f})",
                flush=True,
            )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "span": span,
                "span_tokens": span_toks,
                "scores": {k: v["p2_wk"] for k, v in scores.items()},
                "drop": drop,
                "outside_open_delta_vs_iso": oo - iso,
                "no_internal_delta_vs_iso": ooni - iso,
                "no_internal_delta_vs_outside_open": ooni - oo,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    for s in all_summaries:
        print(
            f"  {s['object']:18s} outside_open={s['scores']['outside_open']:.3f} "
            f"no_internal={s['scores']['outside_open_no_obj_internal']:.3f} "
            f"Δ={s['no_internal_delta_vs_outside_open']:+.3f}",
            flush=True,
        )
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
