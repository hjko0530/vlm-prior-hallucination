#!/usr/bin/env python3
"""All-open baseline: block only per-task greedy head sets per role.

Refs: baseline, isolate, all_queries→object (full open, object→out blocked).
Then same all-open but block greedy (L,h) on the role's query position only:
  last, im_start, im_end_user, qmark, and union all four.

Greedy sets loaded from prior head-knockout summaries.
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
    patch_token_reads_object,
)
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_all_open_block_greedy_heads"
)

_ORIG = qwen_vl.eager_attention_forward

ROLE_SUMMARY = {
    "last": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_last_head_knockout"
    / "summary.json",
    "im_start": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_imstart_head_knockout"
    / "summary.json",
    "qmark": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_knockout"
    / "role_qmark"
    / "summary.json",
    "im_end_user": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_knockout"
    / "role_im_end_user"
    / "summary.json",
}

ROLE_QUERY_KEY = {
    "last": "last",
    "im_start": "im_start",
    "qmark": "qmark",
    "im_end_user": "im_end_user",
}


def load_greedy_sets() -> dict[str, dict[str, list[tuple[int, int]]]]:
    """role -> object -> list of (L,h)."""
    out: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for role, path in ROLE_SUMMARY.items():
        if not path.exists():
            raise SystemExit(f"missing summary: {path}")
        by_obj = {}
        for row in json.loads(path.read_text()):
            obj = row["object"]
            g = row.get("greedy") or []
            if not g:
                by_obj[obj] = []
                continue
            blocked = g[-1].get("blocked") or []
            by_obj[obj] = [(int(L), int(h)) for L, h in blocked]
        out[role] = by_obj
    return out


@contextmanager
def patch_all_open_per_query_head_blocks(
    object_positions: list[int],
    query_head_blocks: dict[int, set[tuple[int, int]]],
    *,
    block_object_reads_out: bool = True,
):
    """All non-object queries may read object; per-query (L,h) blocks."""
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
            obj_set = set(obj_q.tolist())
            for qi in range(q_len):
                if qi in obj_set:
                    continue
                blocked_h = {h for (ell, h) in query_head_blocks.get(qi, set()) if ell == L}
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
def run_score(model, processor, prompt, span, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return sc


def build_block_map(roles: dict, role: str, greedy: list[tuple[int, int]]) -> dict[int, set[tuple[int, int]]]:
    key = ROLE_QUERY_KEY[role]
    qi = roles.get(key)
    if qi is None or not greedy:
        return {}
    return {qi: set(greedy)}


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

    greedy_by_role = load_greedy_sets()
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "all non-object queries→object; block greedy (L,h) on role query only"
                ),
                "roles": list(ROLE_SUMMARY.keys()),
            },
            indent=2,
        )
    )

    print(f"all-open block-greedy n={len(tasks)}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    all_summaries = []

    conditions = [
        "baseline",
        "isolate",
        "all_open",
        "block_greedy_last",
        "block_greedy_im_start",
        "block_greedy_im_end",
        "block_greedy_qmark",
        "block_greedy_all_roles",
    ]

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            labels = [processor.tokenizer.decode([i]) for i in ids]
            span = find_token_span(processor.tokenizer, ids, obj)
            roles = find_roles(labels, span)
            non_obj = [i for i in range(len(ids)) if i not in set(span)]

            role_greedy = {r: greedy_by_role[r].get(obj, []) for r in ROLE_SUMMARY}
            print(f"\n######## {obj} ########", flush=True)
            for r, gs in role_greedy.items():
                heads = ", ".join(f"L{L}H{h}" for L, h in gs) if gs else "(empty)"
                print(f"  greedy {r:12s}: n={len(gs)} | {heads}", flush=True)

            block_maps = {
                "block_greedy_last": build_block_map(roles, "last", role_greedy["last"]),
                "block_greedy_im_start": build_block_map(
                    roles, "im_start", role_greedy["im_start"]
                ),
                "block_greedy_im_end": build_block_map(
                    roles, "im_end_user", role_greedy["im_end_user"]
                ),
                "block_greedy_qmark": build_block_map(roles, "qmark", role_greedy["qmark"]),
            }
            union: dict[int, set[tuple[int, int]]] = {}
            for bm in block_maps.values():
                for qi, hs in bm.items():
                    union.setdefault(qi, set()).update(hs)
            block_maps["block_greedy_all_roles"] = union

            results = {}
            results["baseline"] = run_score(
                model, processor, prompt, span, ex["wk_answers"], ex["cf_answer"], nullcontext()
            )
            results["isolate"] = run_score(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_token_reads_object(span, set()),
            )
            results["all_open"] = run_score(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_token_reads_object(span, set(non_obj)),
            )
            for cname, bmap in block_maps.items():
                results[cname] = run_score(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    patch_all_open_per_query_head_blocks(span, bmap),
                )

            iso_p = results["isolate"]["p2_wk"]
            all_p = results["all_open"]["p2_wk"]
            drop = results["baseline"]["p2_wk"] - iso_p
            room = all_p - iso_p
            print(
                f"  REF base={results['baseline']['p2_wk']:.3f} iso={iso_p:.3f} "
                f"all_open={all_p:.3f} drop={drop:+.3f} room={room:+.3f}",
                flush=True,
            )
            for cname in conditions[3:]:
                p = results[cname]["p2_wk"]
                d_all = p - all_p
                frac = (all_p - p) / room if room > 1e-6 else None
                rec = {
                    "phase": "score",
                    "object": obj,
                    "condition": cname,
                    "p2_wk": p,
                    "delta_vs_all_open": d_all,
                    "frac_of_all_open_room": frac,
                    "blocked_heads": {
                        ROLE_QUERY_KEY.get(r.replace("block_greedy_", ""), r): role_greedy.get(
                            r.replace("block_greedy_", ""), []
                        )
                        for r in [cname]
                    },
                }
                if cname == "block_greedy_all_roles":
                    rec["blocked_by_query"] = {
                        str(qi): [list(x) for x in sorted(hs)]
                        for qi, hs in union.items()
                    }
                else:
                    role_key = cname.replace("block_greedy_", "")
                    if role_key == "im_end":
                        role_key = "im_end_user"
                    rec["greedy_heads"] = role_greedy.get(role_key, [])
                fout.write(json.dumps(rec) + "\n")
                frac_s = f"{frac:.2f}" if frac is not None else "n/a"
                print(
                    f"    {cname:26s} P={p:.3f} ΔvsAll={d_all:+.3f} hide_frac={frac_s}",
                    flush=True,
                )

            for cname in conditions[:3]:
                fout.write(
                    json.dumps(
                        {
                            "phase": "score",
                            "object": obj,
                            "condition": cname,
                            "p2_wk": results[cname]["p2_wk"],
                        }
                    )
                    + "\n"
                )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "greedy_sets": role_greedy,
                "scores": {k: v["p2_wk"] for k, v in results.items()},
                "iso_p2_wk": iso_p,
                "all_open_p2_wk": all_p,
                "drop": drop,
                "all_open_room": room,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    print("\n=== CROSS-TASK (frac of all_open room hidden) ===", flush=True)
    for cname in conditions[3:]:
        fracs = []
        for s in all_summaries:
            p = s["scores"][cname]
            room = s["all_open_room"]
            if room > 1e-6:
                fracs.append((s["object"], (s["all_open_p2_wk"] - p) / room))
        mean_f = sum(f for _, f in fracs) / len(fracs) if fracs else 0
        detail = ", ".join(f"{o}:{f:.2f}" for o, f in fracs)
        print(f"  {cname:26s} mean_frac={mean_f:.2f} | {detail}")

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
