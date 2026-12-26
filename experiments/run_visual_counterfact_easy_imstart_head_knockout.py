#!/usr/bin/env python3
"""Per-head knockout on assistant <|im_start|> reading object (easy oro tasks).

Base (prior ON)
  Named prompt, no_img. Object→out always blocked.
  Only assistant <|im_start|> may read object keys — ALL layers, ALL heads.
  Other non-object queries stay blocked from object.

Phase A — single-head knockout (layers 18..21)
  For L in [18,19,20,21], for each head h:
    base, but block outside→object on head (L,h) for im_start.
  Rank by how much P(WK) drops vs base (prior hidden).

Phase B — greedy multi-head knockout
  Pool = heads in L18-21 (or top-K by single drop).
  Iteratively add the head whose additional block most reduces P(WK).

Heads within a layer have no order — hence leave-one-out then greedy combos.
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
from run_visual_counterfact_easy_cumulative_layer_open import (  # noqa: E402
    ALL_ROLES,
    find_roles,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_knockout"
)


def pick_layers_from_summary(summary_path: Path, role: str, top_k: int = 4) -> list[int]:
    data = json.loads(summary_path.read_text())
    scores: dict[int, float] = {}
    for task in data:
        info = (task.get("by_role") or {}).get(role) or {}
        for row in info.get("top_prior_restore_layers") or []:
            L = int(row["layer"])
            scores[L] = scores.get(L, 0.0) + float(row["marginal_delta_p"])
        for key in (
            "best_marginal_delta_p_layer",
            "best_ng_l2_layer",
            "best_ng_proj_layer",
            "best_marginal_proj_layer",
        ):
            L = info.get(key)
            if L is not None and isinstance(L, int):
                scores.setdefault(L, 0.0)
                scores[L] += 1e-3
    if not scores:
        raise SystemExit(f"no layer peaks for role={role} in {summary_path}")
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [L for L, _ in ranked[:top_k]]


def pick_layers_for_task(task_info: dict, role: str, top_k: int = 4) -> list[int]:
    info = (task_info.get("by_role") or {}).get(role) or {}
    scores: dict[int, float] = {}
    for row in info.get("top_prior_restore_layers") or []:
        L = int(row["layer"])
        scores[L] = scores.get(L, 0.0) + float(row["marginal_delta_p"])
    for key, w in (
        ("best_marginal_delta_p_layer", 0.05),
        ("best_ng_l2_layer", 0.01),
        ("best_ng_proj_layer", 0.01),
        ("best_marginal_proj_layer", 0.01),
    ):
        L = info.get(key)
        if L is not None and isinstance(L, int):
            scores[L] = scores.get(L, 0.0) + w
    if not scores:
        return []
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [L for L, _ in ranked[:top_k]]
_ORIG = qwen_vl.eager_attention_forward


@contextmanager
def patch_query_reads_object(
    object_positions: list[int],
    query_positions: list[int],
    *,
    blocked_heads: set[tuple[int, int]] | None = None,
    only_layers: set[int] | None = None,
    block_object_reads_out: bool = True,
):
    """Allow `query_positions` to read object, except blocked heads.

    - Other queries: never read object.
    - Object→out: blocked if block_object_reads_out.
    - only_layers: if set, queries may only read object on those layers
      (all heads except blocked); other layers fully block outside→object.
      if None: all layers allowed (except blocked heads).
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    qset = set(query_positions)
    blocked = blocked_heads or set()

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
        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        if block_object_reads_out and obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_k.numel():
            layer_ok = only_layers is None or L in only_layers
            blocked_h = {h for (ell, h) in blocked if ell == L}
            for qi in range(q_len):
                if qi in set(obj_q.tolist()):
                    continue
                if qi not in qset or not layer_ok:
                    attn_weights[:, :, qi, obj_k] = neg
                    continue
                # allowed query on allowed layer: block specific heads
                for h in blocked_h:
                    if 0 <= h < nH:
                        attn_weights[:, h, qi, obj_k] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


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
def run_score(
    model,
    processor,
    prompt,
    obj_span,
    wk_answers,
    cf_answer,
    *,
    mode: str,
    query_positions: list[int] | None = None,
    blocked_heads: set[tuple[int, int]] | None = None,
    only_layers: set[int] | None = None,
):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "isolate":
        ctx = patch_query_reads_object(obj_span, [], blocked_heads=set())
    elif mode == "imstart_base":
        # im_start reads object all layers/heads
        ctx = patch_query_reads_object(
            obj_span, query_positions or [], blocked_heads=set(), only_layers=None
        )
    else:  # knockout
        ctx = patch_query_reads_object(
            obj_span,
            query_positions or [],
            blocked_heads=blocked_heads or set(),
            only_layers=only_layers,
        )
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    score = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return score


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument(
        "--role",
        choices=list(ALL_ROLES),
        default="im_start",
        help="Which query token may read object in the base condition",
    )
    p.add_argument("--layers", nargs="+", type=int, default=None)
    p.add_argument(
        "--from_cumulative_summary",
        type=Path,
        default=None,
        help="Auto-pick peak prior-restore layers (per-task unless --shared_layers)",
    )
    p.add_argument(
        "--shared_layers",
        action="store_true",
        help="One shared layer set for all tasks (union of peaks)",
    )
    p.add_argument("--top_k_layers", type=int, default=4)
    p.add_argument("--greedy_max_steps", type=int, default=12)
    p.add_argument("--greedy_min_drop", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=24)
    p.add_argument("--skip_greedy", action="store_true")
    args = p.parse_args()

    if args.layers is None and args.from_cumulative_summary is None:
        # legacy default for im_start
        args.layers = [18, 19, 20, 21]

    shared_layers = None
    cum_by_obj = {}
    if args.from_cumulative_summary is not None:
        cum_data = json.loads(args.from_cumulative_summary.read_text())
        cum_by_obj = {t["object"]: t for t in cum_data}
        if args.layers is not None:
            shared_layers = sorted(set(args.layers))
        elif args.shared_layers:
            shared_layers = pick_layers_from_summary(
                args.from_cumulative_summary, args.role, args.top_k_layers
            )
    elif args.layers is not None:
        shared_layers = sorted(set(args.layers))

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

    out = args.out_dir / f"role_{args.role}"
    out.mkdir(parents=True, exist_ok=True)

    layer_note = (
        f"shared={shared_layers}"
        if shared_layers is not None
        else f"per-task top{args.top_k_layers} from cumulative"
    )
    print(
        f"{args.role} head knockout n={len(tasks)} layers={layer_note} "
        f"objects={[t['object'] for t in tasks]}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = int(cfg.num_attention_heads)
    nL = len(model.model.language_model.layers)
    print(f"nL={nL} nH={nH}", flush=True)

    (out / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "role": args.role,
                "shared_layers": shared_layers,
                "per_task_layers": shared_layers is None,
                "top_k_layers": args.top_k_layers,
                "from_cumulative_summary": (
                    str(args.from_cumulative_summary)
                    if args.from_cumulative_summary
                    else None
                ),
                "nH": nH,
                "protocol": (
                    f"base: only query role={args.role} reads object (all L/H); "
                    f"knockout heads on peak layers; then greedy multi-head block"
                ),
            },
            indent=2,
        )
    )

    t0 = time.time()
    all_summaries = []

    with (out / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            if shared_layers is not None:
                task_layers = list(shared_layers)
            else:
                task_layers = pick_layers_for_task(
                    cum_by_obj[obj], args.role, args.top_k_layers
                )
                if not task_layers:
                    print(f"SKIP {obj}: no peak layers for {args.role}", flush=True)
                    continue
            task_layers = sorted(set(task_layers))

            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)[
                "input_ids"
            ][0].tolist()
            labels = [tok.decode([i]) for i in ids]
            span = find_token_span(tok, ids, obj)
            roles = find_roles(labels, span)
            qi = roles.get(args.role)
            if qi is None:
                print(f"SKIP {obj}: role {args.role} missing", flush=True)
                continue
            print(
                f"\n######## {obj} role={args.role} q={qi} {labels[qi]!r} "
                f"knock_layers={task_layers} ########",
                flush=True,
            )

            base_full = run_score(
                model, processor, prompt, span, ex["wk_answers"], ex["cf_answer"],
                mode="baseline",
            )
            iso = run_score(
                model, processor, prompt, span, ex["wk_answers"], ex["cf_answer"],
                mode="isolate",
            )
            role_base = run_score(
                model, processor, prompt, span, ex["wk_answers"], ex["cf_answer"],
                mode="imstart_base", query_positions=[qi],
            )
            # prior recoverable by this role alone
            room = role_base["p2_wk"] - iso["p2_wk"]
            print(
                f"  REF full={base_full['p2_wk']:.3f} iso={iso['p2_wk']:.3f} "
                f"{args.role}_allL={role_base['p2_wk']:.3f} room={room:+.3f}",
                flush=True,
            )
            for tag, sc in (
                ("baseline", base_full),
                ("isolate", iso),
                (f"{args.role}_base", role_base),
            ):
                fout.write(
                    json.dumps(
                        {
                            "phase": "ref",
                            "object": obj,
                            "role": args.role,
                            "config": tag,
                            "p2_wk": sc["p2_wk"],
                        }
                    )
                    + "\n"
                )

            if room < 0.05:
                print(
                    f"  WARN: {args.role} base barely above isolate; knockout signal weak",
                    flush=True,
                )

            # --- Phase A: single head knockout per layer ---
            head_rows = []
            for L in task_layers:
                print(f"  --- L{L} single-head knockout ---", flush=True)
                layer_best = None
                for h in range(nH):
                    sc = run_score(
                        model,
                        processor,
                        prompt,
                        span,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        mode="knockout",
                        query_positions=[qi],
                        blocked_heads={(L, h)},
                        only_layers=None,  # other layers fully open
                    )
                    # drop from imstart base (= prior hidden)
                    d = role_base["p2_wk"] - sc["p2_wk"]
                    # fraction of im_start-restored prior removed
                    frac = d / room if room > 1e-6 else None
                    row = {
                        "phase": "single_head",
                        "object": obj,
                        "layer": L,
                        "head": h,
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_role_base": d,
                        "frac_of_role_room": frac,
                    }
                    fout.write(json.dumps(row) + "\n")
                    head_rows.append(row)
                    if layer_best is None or d > layer_best["delta_vs_role_base"]:
                        layer_best = row
                print(
                    f"    L{L} best H{layer_best['head']}: "
                    f"P={layer_best['p2_wk']:.3f} Δvs_base={layer_best['delta_vs_role_base']:+.3f} "
                    f"frac={layer_best['frac_of_role_room']} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                # top-3 this layer
                top3 = sorted(
                    [r for r in head_rows if r["layer"] == L],
                    key=lambda r: -r["delta_vs_role_base"],
                )[:3]
                print(
                    "    top3: "
                    + ", ".join(
                        f"H{r['head']}(Δ={r['delta_vs_role_base']:+.3f})" for r in top3
                    ),
                    flush=True,
                )

            head_rows.sort(key=lambda r: -r["delta_vs_role_base"])
            print("  TOP heads overall:", flush=True)
            for r in head_rows[:10]:
                print(
                    f"    L{r['layer']}H{r['head']:02d} Δ={r['delta_vs_role_base']:+.3f} "
                    f"P={r['p2_wk']:.3f} frac={r['frac_of_role_room']}",
                    flush=True,
                )

            # --- Phase B: greedy ---
            greedy_path = []
            if not args.skip_greedy:
                print("  --- greedy multi-head knockout ---", flush=True)
                pool = [
                    (r["layer"], r["head"])
                    for r in head_rows[: args.greedy_pool]
                ]
                # ensure all heads with Δ>0.01 included
                for r in head_rows:
                    if r["delta_vs_role_base"] > 0.01:
                        pair = (r["layer"], r["head"])
                        if pair not in pool:
                            pool.append(pair)
                print(f"    pool size={len(pool)}", flush=True)

                chosen: set[tuple[int, int]] = set()
                remaining = set(pool)
                cur_p = role_base["p2_wk"]
                cache: dict[frozenset, float] = {frozenset(): role_base["p2_wk"]}

                for step in range(1, args.greedy_max_steps + 1):
                    if not remaining:
                        break
                    best_h, best_p = None, None
                    for Lh in sorted(remaining):
                        key = frozenset(chosen | {Lh})
                        if key not in cache:
                            sc = run_score(
                                model,
                                processor,
                                prompt,
                                span,
                                ex["wk_answers"],
                                ex["cf_answer"],
                                mode="knockout",
                                query_positions=[qi],
                                blocked_heads=set(key),
                            )
                            cache[key] = sc["p2_wk"]
                            fout.write(
                                json.dumps(
                                    {
                                        "phase": "greedy_probe",
                                        "object": obj,
                                        "step": step,
                                        "candidate": list(Lh),
                                        "blocked": [list(x) for x in sorted(key)],
                                        "p2_wk": cache[key],
                                    }
                                )
                                + "\n"
                            )
                        p_wk = cache[key]
                        # want minimize P (hide prior)
                        if best_p is None or p_wk < best_p:
                            best_h, best_p = Lh, p_wk
                    assert best_h is not None and best_p is not None
                    step_drop = cur_p - best_p
                    chosen.add(best_h)
                    remaining.discard(best_h)
                    entry = {
                        "step": step,
                        "added": list(best_h),
                        "blocked": [list(x) for x in sorted(chosen)],
                        "p2_wk": best_p,
                        "delta_vs_role_base": role_base["p2_wk"] - best_p,
                        "step_drop": step_drop,
                        "frac_of_role_room": (
                            (role_base["p2_wk"] - best_p) / room if room > 1e-6 else None
                        ),
                        "vs_isolate": best_p - iso["p2_wk"],
                    }
                    greedy_path.append(entry)
                    fout.write(
                        json.dumps({"phase": "greedy", "object": obj, **entry}) + "\n"
                    )
                    print(
                        f"    step{step:02d} +L{best_h[0]}H{best_h[1]:02d} "
                        f"set={entry['blocked']} P={best_p:.3f} "
                        f"drop_step={step_drop:+.3f} "
                        f"frac_room={entry['frac_of_role_room']} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    cur_p = best_p
                    if step_drop < args.greedy_min_drop:
                        print("    early stop", flush=True)
                        break

            # also: knock out ALL heads on one layer (sanity)
            print("  --- whole-layer knockout (all heads on one L) ---", flush=True)
            layer_ko = []
            for L in task_layers:
                blocked = {(L, h) for h in range(nH)}
                sc = run_score(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    mode="knockout",
                    query_positions=[qi],
                    blocked_heads=blocked,
                )
                d = role_base["p2_wk"] - sc["p2_wk"]
                rec = {
                    "phase": "whole_layer",
                    "object": obj,
                    "layer": L,
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_role_base": d,
                    "frac_of_role_room": d / room if room > 1e-6 else None,
                }
                fout.write(json.dumps(rec) + "\n")
                layer_ko.append(rec)
                print(
                    f"    knock all H on L{L}: P={sc['p2_wk']:.3f} Δ={d:+.3f} "
                    f"frac={rec['frac_of_role_room']}",
                    flush=True,
                )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "query_idx": qi,
                "role": args.role,
                "base_full_p2_wk": base_full["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "role_base_p2_wk": role_base["p2_wk"],
                "role_room": room,
                "top_heads": head_rows[:20],
                "per_layer_best": [
                    max(
                        [r for r in head_rows if r["layer"] == L],
                        key=lambda r: r["delta_vs_role_base"],
                    )
                    for L in task_layers
                ],
                "whole_layer_knockout": layer_ko,
                "greedy": greedy_path,
                "layers": task_layers,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (out / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"L{r['layer']}H{r['head']}(Δ={r['delta_vs_role_base']:+.2f})"
            for r in s["top_heads"][:5]
        )
        g = s["greedy"][-1] if s["greedy"] else None
        gstr = ""
        if g:
            gstr = (
                f" | greedy n={len(g['blocked'])} P={g['p2_wk']:.3f} "
                f"frac_room={g['frac_of_role_room']}"
            )
        print(
            f"  {s['object']:20s} base={s['role_base_p2_wk']:.2f} "
            f"room={s['role_room']:.2f} layers={s.get('layers')} | {tops}{gstr}",
            flush=True,
        )

    (out / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
