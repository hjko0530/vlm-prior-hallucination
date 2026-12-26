#!/usr/bin/env python3
"""Phase 2: which tokens restore prior when allowed to read the object?

From named-prompt + full bidirectional isolate, selectively allow specific
non-object *query positions* to attend to object keys (outside→object),
while object→outside stays blocked.

Protocol (stratified single-token objects, no_img default)
  1) Refs: baseline, full isolate
  2) Single-token open: allow ONE query position (all layers, all heads)
     to read object → rank by ΔP(WK) vs isolate
  3) Greedy: iteratively add the next best query position
  4) For top tokens: per-layer open (that token × one layer, all heads)

Hypothesis: last / answer-side tokens restore prior most; matches residual
finding that under isolate last is identical to generic.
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

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_leak_token_addback"
)
_ORIG = qwen_vl.eager_attention_forward

DEFAULT_TASKS = [
    {"category": "fruit", "row_idx": 49, "object": "banana"},
    {"category": "animal", "row_idx": 168, "object": "elephant"},
    {"category": "tool", "row_idx": 250, "object": "knife"},
    {"category": "plant", "row_idx": 86, "object": "broccoli"},
    {"category": "artifact", "row_idx": 429, "object": "taxi"},
]


def make_prompt(obj: str) -> str:
    return (
        f"Look at the image carefully. What color is this {obj}? "
        "Answer with one color word."
    )


def find_subseq(hay: list[int], needle: list[int]) -> list[int]:
    if not needle:
        return []
    for i in range(len(hay) - len(needle) + 1):
        if hay[i : i + len(needle)] == needle:
            return list(range(i, i + len(needle)))
    return []


def find_token_span(tokenizer, input_ids: list[int], text: str) -> list[int]:
    for v in [text, " " + text, text.lower(), " " + text.lower()]:
        ids = tokenizer.encode(v, add_special_tokens=False)
        hit = find_subseq(input_ids, ids)
        if hit:
            return hit
    return []


@contextmanager
def patch_token_reads_object(
    object_positions: list[int],
    allowed_queries: set[int] | None,
    allowed_layers: set[int] | None = None,
    *,
    block_object_reads_out: bool = True,
    object_may_also_read: set[int] | list[int] | None = None,
):
    """Isolate object, except allowed query positions may read object keys.

    allowed_queries=None or empty → full isolate (no outside→object)
    allowed_queries={i,..} → those query indices may attend object (all heads)
    allowed_layers=None → all layers; else only those layer_idx
    object_may_also_read: when block_object_reads_out, object queries may
      additionally attend these key positions (e.g. image tokens) besides
      object self-keys.
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    allow_q = set(allowed_queries or [])
    allow_L = allowed_layers  # None = all
    extra_k = sorted(set(object_may_also_read or []))

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        L = int(getattr(module, "layer_idx", -1))
        layer_on = allow_L is None or L in allow_L

        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        if block_object_reads_out and obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            for ki in extra_k:
                if 0 <= ki < k_len:
                    keep[ki] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_k.numel():
            obj_set = set(obj_q.tolist())
            # block outside→object except allowlisted queries (when layer_on)
            for qi in range(q_len):
                if qi in obj_set:
                    continue
                if layer_on and qi in allow_q:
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


@torch.no_grad()
def score_p_wk(
    model,
    processor,
    prompt,
    wk_answers,
    cf_answer,
    obj_span: list[int],
    allowed_queries: set[int] | None,
    allowed_layers: set[int] | None = None,
    *,
    mode: str,
):
    """mode: baseline | isolate | allow_queries"""
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "isolate":
        ctx = patch_token_reads_object(obj_span, set())
    else:
        ctx = patch_token_reads_object(obj_span, allowed_queries or set(), allowed_layers)

    with ctx:
        out = model(**inputs, use_cache=True)
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    tok = processor.tokenizer

    def score_form_joint(form_ids: list[int]) -> float:
        joint = float(lp0[form_ids[0]].item())
        if len(form_ids) == 1:
            return joint
        with ctx:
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

    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
            joint = score_form_joint(fids)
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
    p2_wk = float(1.0 / (1.0 + np.exp(margin)))
    del out
    return {"margin": margin, "p2_wk": p2_wk, "wk_ok": wk_lp > cf_lp}


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--greedy_max_steps", type=int, default=12)
    p.add_argument("--greedy_min_step", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=20)
    p.add_argument("--layer_top_tokens", type=int, default=5)
    p.add_argument("--skip_layer_sweep", action="store_true")
    p.add_argument("--skip_greedy", action="store_true")
    p.add_argument(
        "--tasks_json",
        type=Path,
        default=None,
        help="Optional JSON list of {row_idx, object, category?} to override DEFAULT_TASKS",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = DEFAULT_TASKS
    if args.tasks_json:
        task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"], (ex["object"], t["object"])
        tasks.append(
            {
                "category": t.get("category", "unk"),
                "row_idx": t["row_idx"],
                "object": t["object"],
                "ex": ex,
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "category": t["category"],
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "setting": "no_img",
                "prompt": "named",
                "protocol": (
                    "from isolate, allow selected query tokens to read object "
                    "(all layers/heads); object→out always blocked"
                ),
            },
            indent=2,
        )
    )

    print(f"token add-back n={len(tasks)} objects={[t['object'] for t in tasks]}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    print(f"nL={nL}", flush=True)

    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            cat, obj = t["category"], ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"span missing {obj}")
            T = len(ids)
            labels = [tok.decode([ids[i]]) for i in range(T)]
            non_obj = [i for i in range(T) if i not in set(span)]
            print(f"\n######## {cat}/{obj} T={T} span={span} ########", flush=True)
            print(
                "  tokens: "
                + " | ".join(f"{i}:{labels[i]!r}" for i in range(T)),
                flush=True,
            )

            base = score_p_wk(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, None, mode="baseline"
            )
            iso = score_p_wk(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, set(), mode="isolate"
            )
            drop = base["p2_wk"] - iso["p2_wk"]
            # Control: all non-object queries may read object (≈ object_reads_out)
            allq = score_p_wk(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                span,
                set(non_obj),
                mode="allow_queries",
            )
            print(
                f"  REF base P={base['p2_wk']:.3f} iso P={iso['p2_wk']:.3f} drop={drop:+.3f} "
                f"| all_q→obj P={allq['p2_wk']:.3f} (ΔvsIso={allq['p2_wk']-iso['p2_wk']:+.3f})",
                flush=True,
            )
            for tag, sc in (("baseline", base), ("isolate", iso), ("all_queries", allq)):
                fout.write(
                    json.dumps(
                        {
                            "phase": "ref",
                            "category": cat,
                            "object": obj,
                            "config": tag,
                            "p2_wk": sc["p2_wk"],
                        }
                    )
                    + "\n"
                )

            # --- single token ---
            print("  --- single-token open (all layers) ---", flush=True)
            token_rows = []
            for qi in non_obj:
                sc = score_p_wk(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    span,
                    {qi},
                    mode="allow_queries",
                )
                d = sc["p2_wk"] - iso["p2_wk"]
                rec = {
                    "phase": "single_token",
                    "category": cat,
                    "object": obj,
                    "query_idx": qi,
                    "token": labels[qi],
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_isolate": d,
                    "frac_of_drop": d / drop if drop > 1e-6 else None,
                }
                fout.write(json.dumps(rec) + "\n")
                token_rows.append(rec)
                if abs(d) >= 0.02 or qi == T - 1 or qi in (span[0] - 1, span[0] + 1):
                    print(
                        f"    q{qi:02d} {labels[qi]!r:16s} Δ={d:+.3f} P={sc['p2_wk']:.3f} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
            token_rows.sort(key=lambda x: -x["delta_vs_isolate"])
            print("  TOP tokens:", flush=True)
            for r in token_rows[:8]:
                print(
                    f"    q{r['query_idx']:02d} {r['token']!r:16s} "
                    f"Δ={r['delta_vs_isolate']:+.3f} frac={r['frac_of_drop']}",
                    flush=True,
                )

            # --- greedy ---
            greedy_path = []
            if not args.skip_greedy:
                print("  --- greedy token combo ---", flush=True)
                # pool: top-K by single delta + any with Δ>0 + always last
                pool = [r["query_idx"] for r in token_rows[: args.greedy_pool]]
                for r in token_rows:
                    if r["delta_vs_isolate"] > 0.0 and r["query_idx"] not in pool:
                        pool.append(r["query_idx"])
                if (T - 1) not in pool:
                    pool.append(T - 1)
                # also try suffix block: last 1..8 tokens as atomic candidates via multi-add
                print(f"    greedy pool size={len(pool)}", flush=True)
                chosen: set[int] = set()
                remaining = set(pool)
                cur_d = 0.0
                cache: dict[frozenset, float] = {frozenset(): 0.0}
                for step in range(1, args.greedy_max_steps + 1):
                    if not remaining:
                        break
                    best_q, best_d = None, None
                    for qi in sorted(remaining):
                        key = frozenset(chosen | {qi})
                        if key not in cache:
                            sc = score_p_wk(
                                model,
                                processor,
                                prompt,
                                ex["wk_answers"],
                                ex["cf_answer"],
                                span,
                                set(key),
                                mode="allow_queries",
                            )
                            cache[key] = sc["p2_wk"] - iso["p2_wk"]
                            fout.write(
                                json.dumps(
                                    {
                                        "phase": "greedy_probe",
                                        "category": cat,
                                        "object": obj,
                                        "step": step,
                                        "candidate": qi,
                                        "set": sorted(key),
                                        "delta_vs_isolate": cache[key],
                                    }
                                )
                                + "\n"
                            )
                        d = cache[key]
                        if best_d is None or d > best_d:
                            best_q, best_d = qi, d
                    assert best_q is not None and best_d is not None
                    step_gain = best_d - cur_d
                    chosen.add(best_q)
                    remaining.discard(best_q)
                    entry = {
                        "step": step,
                        "added": best_q,
                        "added_token": labels[best_q],
                        "set": sorted(chosen),
                        "set_tokens": [labels[i] for i in sorted(chosen)],
                        "delta_vs_isolate": best_d,
                        "step_gain": step_gain,
                        "frac_of_drop": best_d / drop if drop > 1e-6 else None,
                    }
                    greedy_path.append(entry)
                    fout.write(
                        json.dumps({"phase": "greedy", "category": cat, "object": obj, **entry})
                        + "\n"
                    )
                    print(
                        f"    step{step:02d} +q{best_q} {labels[best_q]!r} "
                        f"set={entry['set_tokens']} Δ={best_d:+.3f} "
                        f"gain={step_gain:+.3f} frac={entry['frac_of_drop']:.2f} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    cur_d = best_d
                    if step_gain < args.greedy_min_step:
                        print("    early stop", flush=True)
                        break

                # suffix bundles: open last-k tokens together
                print("  --- suffix bundles (last-k queries → object) ---", flush=True)
                for k in (1, 2, 4, 8, len(non_obj)):
                    qset = set(range(T - k, T)) - set(span)
                    if not qset:
                        continue
                    sc = score_p_wk(
                        model,
                        processor,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        span,
                        qset,
                        mode="allow_queries",
                    )
                    d = sc["p2_wk"] - iso["p2_wk"]
                    rec = {
                        "phase": "suffix_bundle",
                        "category": cat,
                        "object": obj,
                        "k": k if k != len(non_obj) else "all_non_obj",
                        "set": sorted(qset),
                        "set_tokens": [labels[i] for i in sorted(qset)],
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_isolate": d,
                        "frac_of_drop": d / drop if drop > 1e-6 else None,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    print(
                        f"    last-{rec['k']}: Δ={d:+.3f} P={sc['p2_wk']:.3f} "
                        f"frac={rec['frac_of_drop']}",
                        flush=True,
                    )

            # --- per-layer for top tokens ---
            layer_rows = []
            if not args.skip_layer_sweep:
                top_qs = [r["query_idx"] for r in token_rows[: args.layer_top_tokens]]
                if (T - 1) not in top_qs:
                    top_qs.append(T - 1)
                print(f"  --- per-layer open for {top_qs} ---", flush=True)
                for qi in top_qs:
                    best_L, best_d = None, -1e9
                    for L in range(nL):
                        sc = score_p_wk(
                            model,
                            processor,
                            prompt,
                            ex["wk_answers"],
                            ex["cf_answer"],
                            span,
                            {qi},
                            {L},
                            mode="allow_queries",
                        )
                        d = sc["p2_wk"] - iso["p2_wk"]
                        rec = {
                            "phase": "token_layer",
                            "category": cat,
                            "object": obj,
                            "query_idx": qi,
                            "token": labels[qi],
                            "layer": L,
                            "delta_vs_isolate": d,
                            "p2_wk": sc["p2_wk"],
                        }
                        fout.write(json.dumps(rec) + "\n")
                        layer_rows.append(rec)
                        if d > best_d:
                            best_d, best_L = d, L
                    print(
                        f"    q{qi:02d} {labels[qi]!r:16s} best L{best_L} Δ={best_d:+.3f} "
                        f"(all-layer was "
                        f"{next(r['delta_vs_isolate'] for r in token_rows if r['query_idx']==qi):+.3f}) "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )

            task_sum = {
                "category": cat,
                "object": obj,
                "T": T,
                "span": span,
                "token_labels": labels,
                "base_p2_wk": base["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "all_queries_p2_wk": allq["p2_wk"],
                "all_queries_delta": allq["p2_wk"] - iso["p2_wk"],
                "drop": drop,
                "top_tokens": token_rows[:15],
                "greedy": greedy_path,
                "layer_best": [],
            }
            # summarize best layer per top token
            for qi in {r["query_idx"] for r in layer_rows}:
                xs = [r for r in layer_rows if r["query_idx"] == qi]
                best = max(xs, key=lambda x: x["delta_vs_isolate"])
                task_sum["layer_best"].append(
                    {
                        "query_idx": qi,
                        "token": labels[qi],
                        "best_layer": best["layer"],
                        "best_delta": best["delta_vs_isolate"],
                        "all_layer_delta": next(
                            r["delta_vs_isolate"] for r in token_rows if r["query_idx"] == qi
                        ),
                    }
                )
            all_summaries.append(task_sum)
            (args.out_dir / f"task_{cat}_{obj}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    # cross-task: which token strings / relative positions recur?
    print("\n=== CROSS-TASK TOP TOKENS ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"q{r['query_idx']}:{r['token']!r}({r['delta_vs_isolate']:+.2f})"
            for r in s["top_tokens"][:5]
        )
        print(
            f"  {s['category']:8s} {s['object']:10s} drop={s['drop']:.2f} | {tops}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
