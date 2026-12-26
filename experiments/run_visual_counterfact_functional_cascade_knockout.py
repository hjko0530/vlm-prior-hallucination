#!/usr/bin/env python3
"""Left-to-right functional cascade head knockout (easy oro tasks).

Protocol (named, no_img, object→out blocked):
  Start isolate. Process roles in causal order:
    qmark → im_end_user → im_start → last

  At step k for role R:
    - Active: all roles up to R may read object (all layers/heads), except
      previously chosen greedy head blocks on earlier roles.
    - Find peak layers for R on this cascade base (whole-layer drop scan).
    - Greedy head KO on R within peak layers (minimize P(WK)).
    - Verify blocking greedy set on R drops prior vs step base; then persist blocks.

  After all four steps, report final P(WK) vs isolate / full functional open.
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

from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_easy_imstart_head_knockout import (  # noqa: E402
    pick_layers_for_task,
    score_p_wk_from_lp,
)
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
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
    / "visual_counterfact_functional_cascade_knockout"
)

CASCADE_ROLES = ("qmark", "im_end_user", "im_start", "last")
_ORIG = qwen_vl.eager_attention_forward


@contextmanager
def patch_cascade_readout(
    object_positions: list[int],
    role_to_qi: dict[str, int],
    active_roles: list[str],
    blocked_by_role: dict[str, set[tuple[int, int]]],
):
    """Multi-role outside→object with per-role head blocks."""
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    active = set(active_roles)
    role_by_qi = {role_to_qi[r]: r for r in role_to_qi if role_to_qi[r] is not None}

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

        if obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_k.numel():
            obj_q_list = set(obj_q.tolist())
            for qi in range(q_len):
                if qi in obj_q_list:
                    continue
                role = role_by_qi.get(qi)
                if role is None or role not in active:
                    attn_weights[:, :, qi, obj_k] = neg
                    continue
                blocked_h = {h for (ell, h) in blocked_by_role.get(role, set()) if ell == L}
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


@torch.no_grad()
def run_score_cascade(
    model,
    processor,
    prompt,
    obj_span,
    wk_answers,
    cf_answer,
    *,
    role_to_qi: dict[str, int],
    active_roles: list[str],
    blocked_by_role: dict[str, set[tuple[int, int]]],
):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    with patch_cascade_readout(obj_span, role_to_qi, active_roles, blocked_by_role):
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    score = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return score


def scan_peak_layers(
    model,
    processor,
    prompt,
    span,
    ex,
    *,
    role_to_qi,
    active_roles,
    blocked_by_role,
    current_role,
    nH,
    nL,
    top_k,
    step_base_p,
):
    """On cascade base, block whole layer on current role; rank by P drop."""
    rows = []
    extra_blocks = dict(blocked_by_role)
    for L in range(nL):
        layer_block = {(L, h) for h in range(nH)}
        trial = {r: set(extra_blocks.get(r, set())) for r in extra_blocks}
        trial[current_role] = trial.get(current_role, set()) | layer_block
        p = run_score_cascade(
            model,
            processor,
            prompt,
            span,
            ex["wk_answers"],
            ex["cf_answer"],
            role_to_qi=role_to_qi,
            active_roles=active_roles,
            blocked_by_role=trial,
        )["p2_wk"]
        drop = step_base_p - p
        rows.append({"layer": L, "p2_wk": p, "drop_vs_step_base": drop})
    rows.sort(key=lambda r: -r["drop_vs_step_base"])
    peak = [r["layer"] for r in rows[:top_k]]
    return peak, rows


def greedy_knockout(
    model,
    processor,
    prompt,
    span,
    ex,
    *,
    role_to_qi,
    active_roles,
    blocked_by_role,
    current_role,
    peak_layers,
    nH,
    step_base_p,
    step_room,
    head_rows,
    greedy_max_steps,
    greedy_min_drop,
    greedy_pool,
    fout,
    obj,
):
    pool = [(r["layer"], r["head"]) for r in head_rows[:greedy_pool]]
    for r in head_rows:
        if r["delta_vs_step_base"] > 0.01:
            pair = (r["layer"], r["head"])
            if pair not in pool:
                pool.append(pair)
    pool = [p for p in pool if p[0] in peak_layers]

    chosen: set[tuple[int, int]] = set()
    remaining = set(pool)
    cur_p = step_base_p
    cache: dict[frozenset, float] = {frozenset(): step_base_p}
    path = []

    for step in range(1, greedy_max_steps + 1):
        if not remaining:
            break
        best_h, best_p = None, None
        for Lh in sorted(remaining):
            key = frozenset(chosen | {Lh})
            if key not in cache:
                trial = {r: set(blocked_by_role.get(r, set())) for r in blocked_by_role}
                trial[current_role] = (
                    trial.get(current_role, set()) | set(key)
                )
                cache[key] = run_score_cascade(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    role_to_qi=role_to_qi,
                    active_roles=active_roles,
                    blocked_by_role=trial,
                )["p2_wk"]
                fout.write(
                    json.dumps(
                        {
                            "phase": "greedy_probe",
                            "object": obj,
                            "role": current_role,
                            "step": step,
                            "candidate": list(Lh),
                            "p2_wk": cache[key],
                        }
                    )
                    + "\n"
                )
            p_wk = cache[key]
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
            "delta_vs_step_base": step_base_p - best_p,
            "step_drop": step_drop,
            "frac_of_step_room": (
                (step_base_p - best_p) / step_room if step_room > 1e-6 else None
            ),
        }
        path.append(entry)
        fout.write(json.dumps({"phase": "greedy", "object": obj, "role": current_role, **entry}) + "\n")
        cur_p = best_p
        if step_drop < greedy_min_drop:
            break
    return path, chosen


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--from_cumulative_summary", type=Path, required=True)
    p.add_argument("--top_k_layers", type=int, default=4)
    p.add_argument(
        "--peak_mode",
        choices=("cascade_scan", "cumulative_prior"),
        default="cascade_scan",
        help="How to pick peak layers at each step",
    )
    p.add_argument("--greedy_max_steps", type=int, default=16)
    p.add_argument("--greedy_min_drop", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=32)
    p.add_argument(
        "--verify_min_frac",
        type=float,
        default=0.15,
        help="Require greedy block to hide at least this frac of step room",
    )
    p.add_argument(
        "--verify_min_abs",
        type=float,
        default=0.05,
        help="Or at least this absolute P(WK) drop vs step base",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    cum_by_obj = {t["object"]: t for t in json.loads(args.from_cumulative_summary.read_text())}
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = int(cfg.num_attention_heads)
    nL = len(model.model.language_model.layers)

    print(
        f"functional CASCADE KO n={len(tasks)} roles={CASCADE_ROLES} "
        f"peak_mode={args.peak_mode} verify_frac={args.verify_min_frac}",
        flush=True,
    )
    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][0].tolist()
            labels = [tok.decode([i]) for i in ids]
            span = find_token_span(tok, ids, obj)
            roles = find_roles(labels, span)
            role_to_qi = {r: roles.get(r) for r in CASCADE_ROLES}

            print(f"\n######## {obj} ########", flush=True)
            for r in CASCADE_ROLES:
                qi = role_to_qi[r]
                lab = labels[qi] if qi is not None else "MISSING"
                print(f"  {r}: q={qi} {lab!r}", flush=True)

            iso = run_score_cascade(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                role_to_qi=role_to_qi,
                active_roles=[],
                blocked_by_role={},
            )
            full_func = run_score_cascade(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                role_to_qi=role_to_qi,
                active_roles=[r for r in CASCADE_ROLES if role_to_qi.get(r) is not None],
                blocked_by_role={},
            )
            print(
                f"  REF iso={iso['p2_wk']:.3f} all4_func={full_func['p2_wk']:.3f} "
                f"room={full_func['p2_wk']-iso['p2_wk']:+.3f}",
                flush=True,
            )

            blocked_by_role: dict[str, set[tuple[int, int]]] = {r: set() for r in CASCADE_ROLES}
            cascade_steps = []
            active_so_far: list[str] = []

            for role in CASCADE_ROLES:
                qi = role_to_qi.get(role)
                if qi is None:
                    print(f"  SKIP step {role}: missing", flush=True)
                    continue

                active_so_far.append(role)
                step_base = run_score_cascade(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    role_to_qi=role_to_qi,
                    active_roles=list(active_so_far),
                    blocked_by_role=blocked_by_role,
                )
                step_room = step_base["p2_wk"] - iso["p2_wk"]
                print(
                    f"\n  --- step {role} active={active_so_far} ---",
                    flush=True,
                )
                print(
                    f"    step_base P={step_base['p2_wk']:.3f} step_room={step_room:+.3f}",
                    flush=True,
                )

                if step_room < 0.03:
                    print("    WARN: tiny step room; KO signal may be weak", flush=True)

                if args.peak_mode == "cascade_scan":
                    peak_layers, layer_scan = scan_peak_layers(
                        model,
                        processor,
                        prompt,
                        span,
                        ex,
                        role_to_qi=role_to_qi,
                        active_roles=list(active_so_far),
                        blocked_by_role=blocked_by_role,
                        current_role=role,
                        nH=nH,
                        nL=nL,
                        top_k=args.top_k_layers,
                        step_base_p=step_base["p2_wk"],
                    )
                    for r in layer_scan[:6]:
                        fout.write(
                            json.dumps(
                                {
                                    "phase": "peak_scan",
                                    "object": obj,
                                    "role": role,
                                    **r,
                                }
                            )
                            + "\n"
                        )
                else:
                    peak_layers = pick_layers_for_task(
                        cum_by_obj[obj], role, args.top_k_layers
                    )
                    layer_scan = []

                if not peak_layers:
                    print(f"    SKIP {role}: no peak layers", flush=True)
                    continue

                print(f"    peak_layers={peak_layers}", flush=True)

                head_rows = []
                for L in peak_layers:
                    for h in range(nH):
                        trial = {r: set(blocked_by_role.get(r, set())) for r in blocked_by_role}
                        trial[role] = trial.get(role, set()) | {(L, h)}
                        p = run_score_cascade(
                            model,
                            processor,
                            prompt,
                            span,
                            ex["wk_answers"],
                            ex["cf_answer"],
                            role_to_qi=role_to_qi,
                            active_roles=list(active_so_far),
                            blocked_by_role=trial,
                        )["p2_wk"]
                        d = step_base["p2_wk"] - p
                        row = {
                            "layer": L,
                            "head": h,
                            "p2_wk": p,
                            "delta_vs_step_base": d,
                            "frac_of_step_room": d / step_room if step_room > 1e-6 else None,
                        }
                        head_rows.append(row)
                        fout.write(
                            json.dumps(
                                {"phase": "single_head", "object": obj, "role": role, **row}
                            )
                            + "\n"
                        )
                head_rows.sort(key=lambda r: -r["delta_vs_step_base"])
                if head_rows:
                    b = head_rows[0]
                    print(
                        f"    best single L{b['layer']}H{b['head']}: "
                        f"P={b['p2_wk']:.3f} Δ={b['delta_vs_step_base']:+.3f}",
                        flush=True,
                    )

                greedy_path, chosen = greedy_knockout(
                    model,
                    processor,
                    prompt,
                    span,
                    ex,
                    role_to_qi=role_to_qi,
                    active_roles=list(active_so_far),
                    blocked_by_role=blocked_by_role,
                    current_role=role,
                    peak_layers=peak_layers,
                    nH=nH,
                    step_base_p=step_base["p2_wk"],
                    step_room=step_room,
                    head_rows=head_rows,
                    greedy_max_steps=args.greedy_max_steps,
                    greedy_min_drop=args.greedy_min_drop,
                    greedy_pool=args.greedy_pool,
                    fout=fout,
                    obj=obj,
                )

                trial = {r: set(blocked_by_role.get(r, set())) for r in blocked_by_role}
                trial[role] = trial.get(role, set()) | chosen
                after_greedy = run_score_cascade(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    role_to_qi=role_to_qi,
                    active_roles=list(active_so_far),
                    blocked_by_role=trial,
                )
                hide = step_base["p2_wk"] - after_greedy["p2_wk"]
                hide_frac = hide / step_room if step_room > 1e-6 else 0.0
                verified = hide >= args.verify_min_abs or hide_frac >= args.verify_min_frac
                print(
                    f"    greedy n={len(chosen)} after P={after_greedy['p2_wk']:.3f} "
                    f"hide={hide:+.3f} frac_step_room={hide_frac:.2f} verified={verified}",
                    flush=True,
                )
                for g in greedy_path:
                    print(
                        f"      step{g['step']:02d} +L{g['added'][0]}H{g['added'][1]:02d} "
                        f"P={g['p2_wk']:.3f} frac={g['frac_of_step_room']}",
                        flush=True,
                    )

                blocked_by_role[role] = blocked_by_role.get(role, set()) | chosen

                after_step = run_score_cascade(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    role_to_qi=role_to_qi,
                    active_roles=list(active_so_far),
                    blocked_by_role=blocked_by_role,
                )
                print(
                    f"    after_step (persist blocks) P={after_step['p2_wk']:.3f} "
                    f"vs_iso={after_step['p2_wk']-iso['p2_wk']:+.3f}",
                    flush=True,
                )

                step_rec = {
                    "role": role,
                    "query_idx": qi,
                    "active_roles": list(active_so_far),
                    "peak_layers": peak_layers,
                    "peak_scan_top": layer_scan[:8] if layer_scan else None,
                    "step_base_p2_wk": step_base["p2_wk"],
                    "step_room": step_room,
                    "top_single": head_rows[:10],
                    "greedy": greedy_path,
                    "greedy_blocked": [list(x) for x in sorted(chosen)],
                    "after_greedy_p2_wk": after_greedy["p2_wk"],
                    "hide_vs_step_base": hide,
                    "hide_frac_step_room": hide_frac,
                    "verified": verified,
                    "after_step_p2_wk": after_step["p2_wk"],
                    "after_step_vs_iso": after_step["p2_wk"] - iso["p2_wk"],
                }
                cascade_steps.append(step_rec)
                fout.write(json.dumps({"phase": "cascade_step", "object": obj, **step_rec}) + "\n")

            final = run_score_cascade(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                role_to_qi=role_to_qi,
                active_roles=[r for r in CASCADE_ROLES if role_to_qi.get(r) is not None],
                blocked_by_role=blocked_by_role,
            )
            total_blocked = sum(len(blocked_by_role[r]) for r in CASCADE_ROLES)
            print(
                f"\n  FINAL cascade P={final['p2_wk']:.3f} "
                f"hide_vs_all4={full_func['p2_wk']-final['p2_wk']:+.3f} "
                f"vs_iso={final['p2_wk']-iso['p2_wk']:+.3f} total_blocked_heads={total_blocked}",
                flush=True,
            )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "iso_p2_wk": iso["p2_wk"],
                "all4_func_p2_wk": full_func["p2_wk"],
                "full_func_room": full_func["p2_wk"] - iso["p2_wk"],
                "cascade_steps": cascade_steps,
                "final_cascade_p2_wk": final["p2_wk"],
                "final_hide_vs_all4": full_func["p2_wk"] - final["p2_wk"],
                "final_frac_all4_room": (
                    (full_func["p2_wk"] - final["p2_wk"]) / (full_func["p2_wk"] - iso["p2_wk"])
                    if full_func["p2_wk"] - iso["p2_wk"] > 1e-6
                    else None
                ),
                "blocked_by_role": {
                    r: [list(h) for h in sorted(blocked_by_role.get(r, set()))]
                    for r in CASCADE_ROLES
                },
                "total_blocked_heads": total_blocked,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        steps = s["cascade_steps"]
        ns = [len(st["greedy_blocked"]) for st in steps]
        ver = [st["verified"] for st in steps]
        print(
            f"  {s['object']:18s} all4={s['all4_func_p2_wk']:.3f} "
            f"final={s['final_cascade_p2_wk']:.3f} "
            f"hide_frac={s['final_frac_all4_room']:.2f} "
            f"greedy_n={ns} verified={ver}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "cascade_roles": CASCADE_ROLES,
                "peak_mode": args.peak_mode,
                "verify_min_frac": args.verify_min_frac,
                "verify_min_abs": args.verify_min_abs,
                "greedy_max_steps": args.greedy_max_steps,
                "top_k_layers": args.top_k_layers,
            },
            indent=2,
        )
    )
    print(f"DONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
