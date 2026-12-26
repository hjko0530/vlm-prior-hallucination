#!/usr/bin/env python3
"""Head knockout on object internal span (peak layers).

Base: outside→object open; object internal open ALL layers/heads; object→out blocked.
Knockout: block object_q→object_k on head (L,h) for L in peak layers.
Greedy: iteratively block heads that most reduce P(WK).

Peak layers from cumulative object-internal summary (per-task top_k).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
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
    / "visual_counterfact_object_internal_head_knockout"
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


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument(
        "--from_cumulative_summary",
        type=Path,
        required=True,
    )
    p.add_argument("--top_k_layers", type=int, default=4)
    p.add_argument("--greedy_max_steps", type=int, default=12)
    p.add_argument("--greedy_min_drop", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=24)
    p.add_argument("--skip_greedy", action="store_true")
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

    print(f"object-internal head KO n={len(tasks)} nH={nH}", flush=True)
    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            task_layers = pick_layers_for_task(cum_by_obj[obj], args.top_k_layers)
            if not task_layers:
                print(f"SKIP {obj}: no peak layers", flush=True)
                continue

            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(processor.tokenizer, ids, obj)

            print(f"\n######## {obj} peak_layers={task_layers} span={span} ########", flush=True)

            no_internal = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_object_internal_control(span, internal_layers=set()),
            )
            internal_base = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_object_internal_control(span, internal_layers=None),
            )
            room = internal_base["p2_wk"] - no_internal["p2_wk"]
            print(
                f"  no_internal={no_internal['p2_wk']:.3f} "
                f"internal_all={internal_base['p2_wk']:.3f} room={room:+.3f}",
                flush=True,
            )

            head_rows = []
            for L in task_layers:
                layer_best = None
                for h in range(nH):
                    sc = run_score(
                        model,
                        processor,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        patch_object_internal_control(
                            span,
                            internal_layers=None,
                            blocked_internal_heads={(L, h)},
                        ),
                    )
                    d = internal_base["p2_wk"] - sc["p2_wk"]
                    row = {
                        "layer": L,
                        "head": h,
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_internal_base": d,
                        "frac_of_room": d / room if room > 1e-6 else None,
                    }
                    head_rows.append(row)
                    fout.write(json.dumps({"phase": "single_head", "object": obj, **row}) + "\n")
                    if layer_best is None or d > layer_best["delta_vs_internal_base"]:
                        layer_best = row
                print(
                    f"    L{L} best H{layer_best['head']}: Δ={layer_best['delta_vs_internal_base']:+.3f} "
                    f"frac={layer_best['frac_of_room']}",
                    flush=True,
                )

            head_rows.sort(key=lambda r: -r["delta_vs_internal_base"])
            print(
                "  TOP: "
                + ", ".join(
                    f"L{r['layer']}H{r['head']}(Δ={r['delta_vs_internal_base']:+.3f})"
                    for r in head_rows[:8]
                ),
                flush=True,
            )

            greedy_path = []
            if not args.skip_greedy and room >= 0.02:
                pool = [(r["layer"], r["head"]) for r in head_rows[: args.greedy_pool]]
                for r in head_rows:
                    if r["delta_vs_internal_base"] > 0.01:
                        p = (r["layer"], r["head"])
                        if p not in pool:
                            pool.append(p)
                chosen: set[tuple[int, int]] = set()
                remaining = set(pool)
                cur_p = internal_base["p2_wk"]
                cache: dict[frozenset, float] = {frozenset(): internal_base["p2_wk"]}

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
                                patch_object_internal_control(
                                    span,
                                    internal_layers=None,
                                    blocked_internal_heads=set(key),
                                ),
                            )
                            cache[key] = sc["p2_wk"]
                        p_wk = cache[key]
                        if best_p is None or p_wk < best_p:
                            best_h, best_p = Lh, p_wk
                    step_drop = cur_p - best_p
                    chosen.add(best_h)
                    remaining.discard(best_h)
                    entry = {
                        "step": step,
                        "added": list(best_h),
                        "blocked": [list(x) for x in sorted(chosen)],
                        "p2_wk": best_p,
                        "delta_vs_internal_base": internal_base["p2_wk"] - best_p,
                        "step_drop": step_drop,
                        "frac_of_room": (
                            (internal_base["p2_wk"] - best_p) / room if room > 1e-6 else None
                        ),
                    }
                    greedy_path.append(entry)
                    fout.write(json.dumps({"phase": "greedy", "object": obj, **entry}) + "\n")
                    print(
                        f"    greedy step{step} +L{best_h[0]}H{best_h[1]:02d} "
                        f"P={best_p:.3f} drop={step_drop:+.3f} frac={entry['frac_of_room']} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    cur_p = best_p
                    if step_drop < args.greedy_min_drop:
                        print("    early stop", flush=True)
                        break

            layer_ko = []
            for L in task_layers:
                blocked = {(L, h) for h in range(nH)}
                sc = run_score(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    patch_object_internal_control(
                        span, internal_layers=None, blocked_internal_heads=blocked
                    ),
                )
                d = internal_base["p2_wk"] - sc["p2_wk"]
                layer_ko.append(
                    {
                        "layer": L,
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_internal_base": d,
                        "frac_of_room": d / room if room > 1e-6 else None,
                    }
                )

            task_sum = {
                "object": obj,
                "span": span,
                "peak_layers": task_layers,
                "no_internal_p2_wk": no_internal["p2_wk"],
                "internal_base_p2_wk": internal_base["p2_wk"],
                "room": room,
                "top_heads": head_rows[:20],
                "whole_layer_knockout": layer_ko,
                "greedy": greedy_path,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
