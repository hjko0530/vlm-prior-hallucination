#!/usr/bin/env python3
"""Head add-back on peak layers for a single functional query role.

Complement to Phase-G knockout: here we *restore* prior from isolate.

Protocol (named, no_img, easy oro tasks)
  Base: full isolate (object↔out blocked).
  Only the chosen query role may read object keys, and only on --layers
  (all heads except when probing a single head / greedy set).

Phases
  A) role×layers base: open role on all heads in peak layers → room vs iso
  B) single-head add-back: open ONE (L,h) in peak layers
  C) greedy: iteratively add the head with largest P(WK) gain
  D) whole-layer add-back: open all heads on one peak layer

Layer choice: pass --layers explicitly, or --from_cumulative_summary
to auto-pick top prior-restore layers per task (union across tasks if shared).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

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
from run_visual_counterfact_easy_cumulative_layer_open import (  # noqa: E402
    ALL_ROLES,
    find_roles,
)
from run_visual_counterfact_easy_imstart_head_knockout import (  # noqa: E402
    patch_query_reads_object,
    run_score,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_addback"
)


def pick_layers_from_summary(summary_path: Path, role: str, top_k: int = 4) -> list[int]:
    """Union of top prior-restore layers across tasks for this role."""
    data = json.loads(summary_path.read_text())
    scores: dict[int, float] = {}
    for task in data:
        info = (task.get("by_role") or {}).get(role) or {}
        for row in info.get("top_prior_restore_layers") or []:
            L = int(row["layer"])
            scores[L] = scores.get(L, 0.0) + float(row["marginal_delta_p"])
        # also include best ΔP / ng peaks
        for key in (
            "best_marginal_delta_p_layer",
            "best_ng_l2_layer",
            "best_ng_proj_layer",
            "best_marginal_proj_layer",
        ):
            L = info.get(key)
            if L is not None and isinstance(L, int):
                scores.setdefault(L, 0.0)
                scores[L] += 1e-3  # tiny bump so peaks enter pool
    if not scores:
        raise SystemExit(f"no layer peaks for role={role} in {summary_path}")
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [L for L, _ in ranked[:top_k]]


def pick_layers_for_task(task_info: dict, role: str, top_k: int = 4) -> list[int]:
    """Per-task peak layers (preferred for head add-back)."""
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


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--role", required=True, choices=list(ALL_ROLES))
    p.add_argument("--layers", nargs="+", type=int, default=None)
    p.add_argument(
        "--from_cumulative_summary",
        type=Path,
        default=None,
        help="If set: auto-pick peak layers (per-task unless --shared_layers)",
    )
    p.add_argument(
        "--shared_layers",
        action="store_true",
        help="Use one shared layer set (union) for all tasks instead of per-task",
    )
    p.add_argument("--top_k_layers", type=int, default=4)
    p.add_argument("--greedy_max_steps", type=int, default=12)
    p.add_argument("--greedy_min_gain", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=24)
    p.add_argument("--skip_greedy", action="store_true")
    args = p.parse_args()

    if args.layers is None and args.from_cumulative_summary is None:
        raise SystemExit("need --layers or --from_cumulative_summary")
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

    # per-role out dir
    out = args.out_dir / f"role_{args.role}"
    out.mkdir(parents=True, exist_ok=True)

    layer_note = (
        f"shared={shared_layers}"
        if shared_layers is not None
        else f"per-task top{args.top_k_layers} from cumulative"
    )
    print(
        f"{args.role} head ADD-BACK n={len(tasks)} layers={layer_note} "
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
                    f"from isolate: only role={args.role} may read object on "
                    f"peak layers; single-head then greedy ADD-BACK"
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
            layer_set = set(task_layers)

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
                f"layers={task_layers} ########",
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
            # role on peak layers, all heads
            role_layers = run_score(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                mode="knockout",  # allowed queries with only_layers, no blocked
                query_positions=[qi],
                blocked_heads=set(),
                only_layers=layer_set,
            )
            # role all layers (upper bound for this role alone)
            role_all = run_score(
                model,
                processor,
                prompt,
                span,
                ex["wk_answers"],
                ex["cf_answer"],
                mode="imstart_base",
                query_positions=[qi],
            )
            room = role_layers["p2_wk"] - iso["p2_wk"]
            print(
                f"  REF full={base_full['p2_wk']:.3f} iso={iso['p2_wk']:.3f} "
                f"role@peakL={role_layers['p2_wk']:.3f} room={room:+.3f} "
                f"role@allL={role_all['p2_wk']:.3f}",
                flush=True,
            )
            for tag, sc in (
                ("baseline", base_full),
                ("isolate", iso),
                ("role_peak_layers", role_layers),
                ("role_all_layers", role_all),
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

            if room < 0.02:
                print(
                    f"  WARN: peak-layer room tiny ({room:+.3f}); "
                    "head signal may be weak",
                    flush=True,
                )

            # --- single-head add-back ---
            # patch: only_layers=peak, but block ALL heads except (L,h)
            # Easier: allow only_layers={L} and blocked = all other heads on L
            # Actually patch blocks listed heads; allowed = all heads not blocked
            # on only_layers. So for single head (L,h): only_layers={L},
            # blocked = {(L, h') for h' != h}.
            print("  --- single-head ADD-BACK ---", flush=True)
            head_rows = []
            for L in task_layers:
                layer_best = None
                for h in range(nH):
                    blocked = {(L, hh) for hh in range(nH) if hh != h}
                    # also: other peak layers must stay fully blocked
                    # → only_layers={L} achieves that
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
                        only_layers={L},
                    )
                    d = sc["p2_wk"] - iso["p2_wk"]
                    frac = d / room if room > 1e-6 else None
                    row = {
                        "phase": "single_head_addback",
                        "object": obj,
                        "layer": L,
                        "head": h,
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_isolate": d,
                        "frac_of_peak_room": frac,
                    }
                    fout.write(json.dumps(row) + "\n")
                    head_rows.append(row)
                    if layer_best is None or d > layer_best["delta_vs_isolate"]:
                        layer_best = row
                print(
                    f"    L{L} best H{layer_best['head']}: "
                    f"P={layer_best['p2_wk']:.3f} Δiso={layer_best['delta_vs_isolate']:+.3f} "
                    f"frac={layer_best['frac_of_peak_room']} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                top3 = sorted(
                    [r for r in head_rows if r["layer"] == L],
                    key=lambda r: -r["delta_vs_isolate"],
                )[:3]
                print(
                    "    top3: "
                    + ", ".join(
                        f"H{r['head']}(Δ={r['delta_vs_isolate']:+.3f})" for r in top3
                    ),
                    flush=True,
                )

            head_rows.sort(key=lambda r: -r["delta_vs_isolate"])
            print("  TOP heads overall:", flush=True)
            for r in head_rows[:10]:
                print(
                    f"    L{r['layer']}H{r['head']:02d} Δ={r['delta_vs_isolate']:+.3f} "
                    f"P={r['p2_wk']:.3f} frac={r['frac_of_peak_room']}",
                    flush=True,
                )

            # --- whole-layer add-back ---
            print("  --- whole-layer ADD-BACK ---", flush=True)
            layer_ab = []
            for L in task_layers:
                sc = run_score(
                    model,
                    processor,
                    prompt,
                    span,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    mode="knockout",
                    query_positions=[qi],
                    blocked_heads=set(),
                    only_layers={L},
                )
                d = sc["p2_wk"] - iso["p2_wk"]
                rec = {
                    "phase": "whole_layer_addback",
                    "object": obj,
                    "layer": L,
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_isolate": d,
                    "frac_of_peak_room": d / room if room > 1e-6 else None,
                }
                fout.write(json.dumps(rec) + "\n")
                layer_ab.append(rec)
                print(
                    f"    open all H on L{L}: P={sc['p2_wk']:.3f} Δ={d:+.3f} "
                    f"frac={rec['frac_of_peak_room']}",
                    flush=True,
                )

            # --- greedy multi-head add-back ---
            # Representation: chosen set of (L,h) that are OPEN.
            # Implementation: only_layers = layers that have ≥1 open head;
            # blocked = all heads on those layers NOT in chosen.
            # For layers with no open head yet, exclude from only_layers.
            greedy_path = []
            if not args.skip_greedy and room >= 0.02:
                print("  --- greedy multi-head ADD-BACK ---", flush=True)
                pool = [(r["layer"], r["head"]) for r in head_rows[: args.greedy_pool]]
                for r in head_rows:
                    if r["delta_vs_isolate"] > 0.01:
                        pair = (r["layer"], r["head"])
                        if pair not in pool:
                            pool.append(pair)
                print(f"    pool size={len(pool)}", flush=True)

                chosen: set[tuple[int, int]] = set()
                remaining = set(pool)
                cur_p = iso["p2_wk"]
                cache: dict[frozenset, float] = {frozenset(): iso["p2_wk"]}

                def score_open_set(open_heads: set[tuple[int, int]]) -> float:
                    if not open_heads:
                        return iso["p2_wk"]
                    layers_used = {L for L, _ in open_heads}
                    blocked = set()
                    for L in layers_used:
                        open_h = {h for (ell, h) in open_heads if ell == L}
                        for h in range(nH):
                            if h not in open_h:
                                blocked.add((L, h))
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
                        only_layers=layers_used,
                    )
                    return sc["p2_wk"]

                for step in range(1, args.greedy_max_steps + 1):
                    if not remaining:
                        break
                    best_h, best_p = None, None
                    for Lh in sorted(remaining):
                        key = frozenset(chosen | {Lh})
                        if key not in cache:
                            cache[key] = score_open_set(set(key))
                            fout.write(
                                json.dumps(
                                    {
                                        "phase": "greedy_probe",
                                        "object": obj,
                                        "step": step,
                                        "candidate": list(Lh),
                                        "open": [list(x) for x in sorted(key)],
                                        "p2_wk": cache[key],
                                    }
                                )
                                + "\n"
                            )
                        p_wk = cache[key]
                        if best_p is None or p_wk > best_p:
                            best_h, best_p = Lh, p_wk
                    assert best_h is not None and best_p is not None
                    step_gain = best_p - cur_p
                    chosen.add(best_h)
                    remaining.discard(best_h)
                    entry = {
                        "step": step,
                        "added": list(best_h),
                        "open": [list(x) for x in sorted(chosen)],
                        "p2_wk": best_p,
                        "delta_vs_isolate": best_p - iso["p2_wk"],
                        "step_gain": step_gain,
                        "frac_of_peak_room": (
                            (best_p - iso["p2_wk"]) / room if room > 1e-6 else None
                        ),
                        "vs_role_peak": best_p - role_layers["p2_wk"],
                    }
                    greedy_path.append(entry)
                    fout.write(
                        json.dumps({"phase": "greedy", "object": obj, **entry}) + "\n"
                    )
                    print(
                        f"    step{step:02d} +L{best_h[0]}H{best_h[1]:02d} "
                        f"set={entry['open']} P={best_p:.3f} "
                        f"gain={step_gain:+.3f} "
                        f"frac_room={entry['frac_of_peak_room']} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    cur_p = best_p
                    if step_gain < args.greedy_min_gain:
                        print("    early stop", flush=True)
                        break

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "query_idx": qi,
                "role": args.role,
                "layers": task_layers,
                "base_full_p2_wk": base_full["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "role_peak_p2_wk": role_layers["p2_wk"],
                "role_all_p2_wk": role_all["p2_wk"],
                "peak_room": room,
                "top_heads": head_rows[:20],
                "per_layer_best": [
                    max(
                        [r for r in head_rows if r["layer"] == L],
                        key=lambda r: r["delta_vs_isolate"],
                    )
                    for L in task_layers
                ],
                "whole_layer_addback": layer_ab,
                "greedy": greedy_path,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (out / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"L{r['layer']}H{r['head']}(Δ={r['delta_vs_isolate']:+.2f})"
            for r in s["top_heads"][:5]
        )
        g = s["greedy"][-1] if s["greedy"] else None
        gstr = ""
        if g:
            gstr = (
                f" | greedy n={len(g['open'])} P={g['p2_wk']:.3f} "
                f"frac_room={g['frac_of_peak_room']}"
            )
        print(
            f"  {s['object']:20s} peak={s['role_peak_p2_wk']:.2f} "
            f"room={s['peak_room']:.2f} | {tops}{gstr}",
            flush=True,
        )

    (out / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
