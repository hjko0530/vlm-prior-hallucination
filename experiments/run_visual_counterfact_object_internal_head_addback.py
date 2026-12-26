#!/usr/bin/env python3
"""Object internal head add-back from peak-layer-all-blocked base.

Base: outside→object open; non-peak layers internal open; peak layers ALL heads
blocked on object_q→object_k.

Phase A — single-head add-back on peak layers (which alone restores prior?)
Phase B — greedy add-back (minimal set / order until prior returns)
Phase C — random proportion: open k/N peak heads (many trials) → threshold?

Answers: specific head combos vs proportion sufficiency.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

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
from run_visual_counterfact_outside_open_block_object_internal import (  # noqa: E402
    patch_object_internal_control,
    run_score,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_object_internal_head_addback"
)


def pick_layers_for_task(task_info: dict, top_k: int = 4) -> list[int]:
    scores: dict[int, float] = {}
    for row in task_info.get("top_prior_restore_layers") or []:
        L = int(row["layer"])
        scores[L] = scores.get(L, 0.0) + float(row["marginal_delta_p"])
    Lb = task_info.get("best_marginal_delta_p_layer")
    if Lb is not None:
        scores.setdefault(int(Lb), 0.0)
        scores[int(Lb)] += 0.05
    if not scores:
        return []
    return [L for L, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_k]]


def peak_blocked_heads(peak_layers: list[int], nH: int) -> set[tuple[int, int]]:
    return {(L, h) for L in peak_layers for h in range(nH)}


def ctx_open_peak_heads(span, peak_layers: list[int], nH: int, opened: set[tuple[int, int]]):
    blocked = peak_blocked_heads(peak_layers, nH) - opened
    return patch_object_internal_control(
        span,
        internal_layers=None,
        blocked_internal_heads=blocked,
    )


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
    p.add_argument("--greedy_max_steps", type=int, default=16)
    p.add_argument("--greedy_min_gain", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=32)
    p.add_argument("--recover_frac", type=float, default=0.8, help="target frac of peak room")
    p.add_argument("--random_trials", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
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
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = int(cfg.num_attention_heads)
    rng = random.Random(args.seed)

    print(f"object-internal head ADD-BACK n={len(tasks)} nH={nH}", flush=True)
    t0 = time.time()
    all_summaries = []

    fracs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            peak_layers = pick_layers_for_task(cum_by_obj[obj], args.top_k_layers)
            if not peak_layers:
                continue
            pool = [(L, h) for L in peak_layers for h in range(nH)]
            n_pool = len(pool)

            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(processor.tokenizer, ids, obj)

            print(f"\n######## {obj} peak={peak_layers} pool={n_pool} ########", flush=True)

            peak_all_blocked = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                ctx_open_peak_heads(span, peak_layers, nH, set()),
            )
            full_internal = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_object_internal_control(span, internal_layers=None),
            )
            peak_room = full_internal["p2_wk"] - peak_all_blocked["p2_wk"]
            target_p = peak_all_blocked["p2_wk"] + args.recover_frac * peak_room

            print(
                f"  peak_blocked={peak_all_blocked['p2_wk']:.3f} "
                f"full={full_internal['p2_wk']:.3f} peak_room={peak_room:+.3f} "
                f"target@{args.recover_frac}={target_p:.3f}",
                flush=True,
            )

            # --- single head add-back ---
            single_rows = []
            for L in peak_layers:
                best_h, best_p, best_d = None, None, -1e9
                for h in range(nH):
                    sc = run_score(
                        model,
                        processor,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        ctx_open_peak_heads(span, peak_layers, nH, {(L, h)}),
                    )
                    d = sc["p2_wk"] - peak_all_blocked["p2_wk"]
                    row = {
                        "layer": L,
                        "head": h,
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_peak_blocked": d,
                        "frac_of_peak_room": d / peak_room if peak_room > 1e-6 else None,
                    }
                    single_rows.append(row)
                    fout.write(json.dumps({"phase": "single_head", "object": obj, **row}) + "\n")
                    if best_d is None or d > best_d:
                        best_h, best_p, best_d = h, sc["p2_wk"], d
                print(
                    f"    L{L} best H{best_h}: P={best_p:.3f} Δ={best_d:+.3f} "
                    f"frac={best_d/peak_room if peak_room>1e-6 else 0:.2f}",
                    flush=True,
                )

            single_rows.sort(key=lambda r: -r["delta_vs_peak_blocked"])
            strong_singles = [r for r in single_rows if (r["frac_of_peak_room"] or 0) > 0.05]
            print(
                f"  singles with frac>5%: {len(strong_singles)} | top: "
                + ", ".join(
                    f"L{r['layer']}H{r['head']}({r['frac_of_peak_room']:.2f})"
                    for r in single_rows[:6]
                ),
                flush=True,
            )

            # --- greedy add-back ---
            print("  --- greedy add-back ---", flush=True)
            pool_cands = [(r["layer"], r["head"]) for r in single_rows[: args.greedy_pool]]
            for r in single_rows:
                if (r["frac_of_peak_room"] or 0) > 0.02:
                    p = (r["layer"], r["head"])
                    if p not in pool_cands:
                        pool_cands.append(p)

            chosen: set[tuple[int, int]] = set()
            remaining = set(pool_cands)
            cur_p = peak_all_blocked["p2_wk"]
            greedy_path = []
            cache: dict[frozenset, float] = {frozenset(): peak_all_blocked["p2_wk"]}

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
                            ex["wk_answers"],
                            ex["cf_answer"],
                            ctx_open_peak_heads(span, peak_layers, nH, set(key)),
                        )
                        cache[key] = sc["p2_wk"]
                    p_wk = cache[key]
                    if best_p is None or p_wk > best_p:
                        best_h, best_p = Lh, p_wk
                step_gain = best_p - cur_p
                chosen.add(best_h)
                remaining.discard(best_h)
                entry = {
                    "step": step,
                    "added": list(best_h),
                    "open": [list(x) for x in sorted(chosen)],
                    "p2_wk": best_p,
                    "delta_vs_peak_blocked": best_p - peak_all_blocked["p2_wk"],
                    "step_gain": step_gain,
                    "frac_of_peak_room": (
                        (best_p - peak_all_blocked["p2_wk"]) / peak_room
                        if peak_room > 1e-6
                        else None
                    ),
                    "hit_recover_target": best_p >= target_p,
                }
                greedy_path.append(entry)
                fout.write(json.dumps({"phase": "greedy", "object": obj, **entry}) + "\n")
                print(
                    f"    step{step:02d} +L{best_h[0]}H{best_h[1]:02d} "
                    f"n={len(chosen)} P={best_p:.3f} gain={step_gain:+.3f} "
                    f"frac={entry['frac_of_peak_room']:.2f} "
                    f"target={'Y' if entry['hit_recover_target'] else 'N'}",
                    flush=True,
                )
                cur_p = best_p
                if step_gain < args.greedy_min_gain:
                    print("    early stop (min gain)", flush=True)
                    break
                if entry["hit_recover_target"]:
                    print("    stop (hit recover target)", flush=True)
                    break

            # --- random proportion sweep ---
            print(f"  --- random proportion ({args.random_trials} trials/frac) ---", flush=True)
            prop_rows = []
            for frac in fracs:
                k = max(1, int(round(frac * n_pool))) if frac > 0 else 0
                if frac >= 1.0:
                    k = n_pool
                trials_p = []
                for trial in range(args.random_trials):
                    if k == 0:
                        p_wk = peak_all_blocked["p2_wk"]
                    elif k >= n_pool:
                        p_wk = full_internal["p2_wk"]
                    else:
                        sample = rng.sample(pool, k)
                        sc = run_score(
                            model,
                            processor,
                            prompt,
                            ex["wk_answers"],
                            ex["cf_answer"],
                            ctx_open_peak_heads(span, peak_layers, nH, set(sample)),
                        )
                        p_wk = sc["p2_wk"]
                    trials_p.append(p_wk)
                mean_p = float(np.mean(trials_p))
                std_p = float(np.std(trials_p))
                rec = {
                    "frac_heads": frac,
                    "k_heads": k,
                    "n_pool": n_pool,
                    "mean_p2_wk": mean_p,
                    "std_p2_wk": std_p,
                    "min_p2_wk": float(min(trials_p)),
                    "max_p2_wk": float(max(trials_p)),
                    "mean_frac_room": (
                        (mean_p - peak_all_blocked["p2_wk"]) / peak_room
                        if peak_room > 1e-6
                        else None
                    ),
                    "frac_trials_hit_target": float(
                        sum(1 for p in trials_p if p >= target_p) / len(trials_p)
                    ),
                }
                prop_rows.append(rec)
                fout.write(json.dumps({"phase": "random_prop", "object": obj, **rec}) + "\n")
                print(
                    f"    frac={frac:.2f} k={k:3d} meanP={mean_p:.3f} "
                    f"room={rec['mean_frac_room']:.2f} "
                    f"hit@{args.recover_frac}={rec['frac_trials_hit_target']:.0%}",
                    flush=True,
                )

            # estimate minimal random fraction for 50% hit target
            min_frac_50 = None
            for rec in prop_rows:
                if rec["frac_trials_hit_target"] >= 0.5:
                    min_frac_50 = rec["frac_heads"]
                    break

            task_sum = {
                "object": obj,
                "peak_layers": peak_layers,
                "n_pool": n_pool,
                "peak_blocked_p2_wk": peak_all_blocked["p2_wk"],
                "full_internal_p2_wk": full_internal["p2_wk"],
                "peak_room": peak_room,
                "recover_frac": args.recover_frac,
                "recover_target_p2_wk": target_p,
                "top_single_addback": single_rows[:15],
                "n_singles_frac_gt_5pct": len(strong_singles),
                "greedy": greedy_path,
                "greedy_n_to_target": next(
                    (g["step"] for g in greedy_path if g["hit_recover_target"]), None
                ),
                "random_proportion": prop_rows,
                "min_random_frac_for_50pct_hit_target": min_frac_50,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        g = s["greedy"][-1] if s["greedy"] else {}
        print(
            f"  {s['object']:18s} singles>5%={s['n_singles_frac_gt_5pct']} "
            f"greedy_n={len(g.get('open',[]))} frac={g.get('frac_of_peak_room')} "
            f"n_to_target={s['greedy_n_to_target']} "
            f"rand50@{s['min_random_frac_for_50pct_hit_target']}",
            flush=True,
        )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
