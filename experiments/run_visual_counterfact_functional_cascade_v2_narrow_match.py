#!/usr/bin/env python3
"""Cascade v2: silence left until P(left blocked + R open) ~= narrow-only(R).

Then greedy head KO on R using cumulative peak layers (not cascade scan).
Left silencing: progressively block ALL heads on left roles (right-to-left).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_easy_imstart_head_knockout import pick_layers_for_task  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import (  # noqa: E402
    CASCADE_ROLES,
    greedy_knockout,
    run_score_cascade,
    scan_peak_layers,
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
    / "visual_counterfact_functional_cascade_v2_narrow_match"
)


def all_heads_all_layers(nL: int, nH: int) -> set[tuple[int, int]]:
    return {(L, h) for L in range(nL) for h in range(nH)}


def pick_peak_layers(
    *,
    role: str,
    task_cum: dict,
    imstart_by_obj: dict[str, dict] | None,
    top_k: int,
    model,
    processor,
    prompt,
    span,
    ex,
    role_to_qi,
    active_roles,
    blocked_by_role,
    nH,
    nL,
    step_base_p,
) -> tuple[list[int], str]:
    """Cumulative by_role for qmark/im_end; imstart summary for im_start; scan for last."""
    peak_layers = pick_layers_for_task(task_cum, role, top_k)
    if peak_layers:
        return peak_layers, "cumulative"

    if role == "im_start" and imstart_by_obj:
        info = imstart_by_obj.get(ex["object"]) or {}
        rows = info.get("whole_layer_knockout") or []
        ranked = sorted(
            rows,
            key=lambda r: -float(r.get("delta_vs_imstart_base") or 0.0),
        )
        peak_layers = [int(r["layer"]) for r in ranked[:top_k]]
        if peak_layers:
            return peak_layers, "imstart_whole_layer"

    peak_layers, _ = scan_peak_layers(
        model,
        processor,
        prompt,
        span,
        ex,
        role_to_qi=role_to_qi,
        active_roles=active_roles,
        blocked_by_role=blocked_by_role,
        current_role=role,
        nH=nH,
        nL=nL,
        top_k=top_k,
        step_base_p=step_base_p,
    )
    return peak_layers, "cascade_scan"


def score_cfg(model, processor, prompt, span, ex, role_to_qi, active, blocked):
    return run_score_cascade(
        model,
        processor,
        prompt,
        span,
        ex["wk_answers"],
        ex["cf_answer"],
        role_to_qi=role_to_qi,
        active_roles=list(active),
        blocked_by_role=blocked,
    )["p2_wk"]


def isolate_left_to_narrow(
    model,
    processor,
    prompt,
    span,
    ex,
    role_to_qi,
    active,
    blocked,
    current_role,
    narrow_target,
    nL,
    nH,
    match_eps,
):
    """Add full-role blocks on left until P ~= narrow_target with current_role open."""
    left = [r for r in active if r != current_role]
    history = []

    def p_now():
        return score_cfg(model, processor, prompt, span, ex, role_to_qi, active, blocked)

    p = p_now()
    history.append({"action": "start", "p2_wk": p, "target": narrow_target})

    if not left:
        return p, history

    # Too high: silence left roles from right to left (closest first)
    for lr in reversed(left):
        if p <= narrow_target + match_eps:
            break
        before = set(blocked.get(lr, set()))
        blocked[lr] = before | all_heads_all_layers(nL, nH)
        p = p_now()
        history.append(
            {
                "action": f"full_silence_{lr}",
                "p2_wk": p,
                "target": narrow_target,
                "gap": p - narrow_target,
            }
        )

    return p, history


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--from_cumulative_summary", type=Path, required=True)
    p.add_argument(
        "--from_imstart_summary",
        type=Path,
        default=HERE
        / "unclear_experiments_qwen2.5"
        / "object_prior_attn_path"
        / "results"
        / "visual_counterfact_easy_imstart_head_knockout"
        / "summary.json",
    )
    p.add_argument("--top_k_layers", type=int, default=4)
    p.add_argument("--match_eps", type=float, default=0.05)
    p.add_argument("--greedy_max_steps", type=int, default=16)
    p.add_argument("--greedy_min_drop", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=32)
    p.add_argument("--verify_min_frac", type=float, default=0.15)
    p.add_argument("--verify_min_abs", type=float, default=0.05)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    cum_by_obj = {t["object"]: t for t in json.loads(args.from_cumulative_summary.read_text())}
    imstart_by_obj: dict[str, dict] = {}
    if args.from_imstart_summary.is_file():
        imstart_by_obj = {
            t["object"]: t for t in json.loads(args.from_imstart_summary.read_text())
        }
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
        f"cascade v2 narrow-match n={len(tasks)} match_eps={args.match_eps}",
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

            blocked = {r: set() for r in CASCADE_ROLES}
            narrow = {}
            for r in CASCADE_ROLES:
                if role_to_qi.get(r) is None:
                    continue
                narrow[r] = score_cfg(
                    model, processor, prompt, span, ex, role_to_qi, [r], blocked
                )

            iso = score_cfg(model, processor, prompt, span, ex, role_to_qi, [], blocked)
            all4 = score_cfg(
                model,
                processor,
                prompt,
                span,
                ex,
                role_to_qi,
                [r for r in CASCADE_ROLES if role_to_qi.get(r) is not None],
                blocked,
            )

            print(f"\n######## {obj} ########", flush=True)
            print(f"  iso={iso:.3f} all4={all4:.3f}", flush=True)
            print(
                "  narrow: "
                + " ".join(f"{r}={narrow[r]:.3f}" for r in CASCADE_ROLES if r in narrow),
                flush=True,
            )

            cascade_steps = []
            active_so_far: list[str] = []

            for role in CASCADE_ROLES:
                if role_to_qi.get(role) is None:
                    continue
                active_so_far.append(role)
                target = narrow[role]
                p_iso, iso_hist = isolate_left_to_narrow(
                    model,
                    processor,
                    prompt,
                    span,
                    ex,
                    role_to_qi,
                    active_so_far,
                    blocked,
                    role,
                    target,
                    nL,
                    nH,
                    args.match_eps,
                )
                step_room = p_iso - iso
                gap = p_iso - target
                matched = abs(gap) <= args.match_eps

                print(
                    f"\n  --- {role} isolate left → narrow match ---",
                    flush=True,
                )
                print(
                    f"    after_isolate P={p_iso:.3f} target={target:.3f} "
                    f"gap={gap:+.3f} matched={matched}",
                    flush=True,
                )
                for h in iso_hist:
                    if h.get("action", "").startswith("full_silence"):
                        print(
                            f"      {h['action']} → P={h['p2_wk']:.3f}",
                            flush=True,
                        )

                peak_layers, peak_source = pick_peak_layers(
                    role=role,
                    task_cum=cum_by_obj[obj],
                    imstart_by_obj=imstart_by_obj,
                    top_k=args.top_k_layers,
                    model=model,
                    processor=processor,
                    prompt=prompt,
                    span=span,
                    ex=ex,
                    role_to_qi=role_to_qi,
                    active_roles=list(active_so_far),
                    blocked_by_role=blocked,
                    nH=nH,
                    nL=nL,
                    step_base_p=p_iso,
                )
                if not peak_layers:
                    print(f"  SKIP {role}: no peak layers", flush=True)
                    continue
                print(f"    peak_layers={peak_layers} source={peak_source}", flush=True)

                head_rows = []
                for L in peak_layers:
                    for h in range(nH):
                        trial = {r: set(blocked.get(r, set())) for r in blocked}
                        trial[role] = trial.get(role, set()) | {(L, h)}
                        pv = score_cfg(
                            model,
                            processor,
                            prompt,
                            span,
                            ex,
                            role_to_qi,
                            active_so_far,
                            trial,
                        )
                        d = p_iso - pv
                        row = {
                            "layer": L,
                            "head": h,
                            "p2_wk": pv,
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
                    blocked_by_role=blocked,
                    current_role=role,
                    peak_layers=peak_layers,
                    nH=nH,
                    step_base_p=p_iso,
                    step_room=step_room if step_room > 1e-6 else 1e-6,
                    head_rows=head_rows,
                    greedy_max_steps=args.greedy_max_steps,
                    greedy_min_drop=args.greedy_min_drop,
                    greedy_pool=args.greedy_pool,
                    fout=fout,
                    obj=obj,
                )

                trial = {r: set(blocked.get(r, set())) for r in blocked}
                trial[role] = trial.get(role, set()) | chosen
                after_greedy = score_cfg(
                    model,
                    processor,
                    prompt,
                    span,
                    ex,
                    role_to_qi,
                    active_so_far,
                    trial,
                )
                hide = p_iso - after_greedy
                hide_frac = hide / step_room if step_room > 1e-6 else 0.0
                verified = hide >= args.verify_min_abs or hide_frac >= args.verify_min_frac
                blocked[role] = blocked.get(role, set()) | chosen
                after_step = score_cfg(
                    model,
                    processor,
                    prompt,
                    span,
                    ex,
                    role_to_qi,
                    active_so_far,
                    blocked,
                )

                print(
                    f"    greedy n={len(chosen)} peak={peak_layers} "
                    f"after_greedy P={after_greedy:.3f} hide={hide:+.3f} "
                    f"frac={hide_frac:.2f} verified={verified}",
                    flush=True,
                )
                for g in greedy_path[:8]:
                    print(
                        f"      +L{g['added'][0]}H{g['added'][1]:02d} "
                        f"P={g['p2_wk']:.3f} frac={g['frac_of_step_room']}",
                        flush=True,
                    )
                if len(greedy_path) > 8:
                    print(f"      ... +{len(greedy_path)-8} more", flush=True)

                step_rec = {
                    "role": role,
                    "narrow_target": target,
                    "peak_layers": peak_layers,
                    "peak_source": peak_source,
                    "isolate_history": iso_hist,
                    "after_isolate_p2_wk": p_iso,
                    "narrow_gap": gap,
                    "narrow_matched": matched,
                    "step_room": step_room,
                    "greedy": greedy_path,
                    "greedy_blocked": [list(x) for x in sorted(chosen)],
                    "after_greedy_p2_wk": after_greedy,
                    "hide_frac": hide_frac,
                    "verified": verified,
                    "after_step_p2_wk": after_step,
                    "left_full_silenced": [
                        r
                        for r in active_so_far[:-1]
                        if len(blocked.get(r, set())) >= nL * nH
                    ],
                }
                cascade_steps.append(step_rec)
                fout.write(json.dumps({"phase": "step", "object": obj, **step_rec}) + "\n")

            final = score_cfg(
                model,
                processor,
                prompt,
                span,
                ex,
                role_to_qi,
                active_so_far,
                blocked,
            )
            print(
                f"\n  FINAL P={final:.3f} hide_vs_all4={all4-final:+.3f} "
                f"vs_iso={final-iso:+.3f}",
                flush=True,
            )

            task_sum = {
                "object": obj,
                "iso_p2_wk": iso,
                "all4_p2_wk": all4,
                "narrow_only": narrow,
                "cascade_steps": cascade_steps,
                "final_p2_wk": final,
                "final_hide_vs_all4": all4 - final,
                "blocked_by_role": {
                    r: [list(h) for h in sorted(blocked.get(r, set()))] for r in CASCADE_ROLES
                },
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        ms = [st["narrow_matched"] for st in s["cascade_steps"]]
        vs = [st["verified"] for st in s["cascade_steps"]]
        ns = [len(st["greedy_blocked"]) for st in s["cascade_steps"]]
        print(
            f"  {s['object']:18s} final={s['final_p2_wk']:.3f} "
            f"hide_all4={s['final_hide_vs_all4']:.3f} "
            f"matched={ms} greedy_n={ns} verified={vs}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"DONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
