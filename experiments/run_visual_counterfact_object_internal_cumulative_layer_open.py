#!/usr/bin/env python3
"""Cumulative layer open for object internal span attention.

Fixed: all non-object→object OPEN (all layers); object→out blocked.
Vary: object_q→object_k within span allowed on layers {0..n} cumulatively.

Find peak layers where prior starts leaking via internal object mixing.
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
    answer_forms,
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
    / "visual_counterfact_object_internal_cumulative_layer_open"
)


def pick_top_prior_layers(curve: list[dict], top_k: int = 4) -> list[dict]:
    rows = [
        (r["n_max"], r.get("marginal_delta_p", 0.0))
        for r in curve
        if isinstance(r.get("n_max"), int) and r.get("marginal_delta_p") is not None
    ]
    pos = sorted([(n, dp) for n, dp in rows if dp > 0], key=lambda x: -x[1])[:top_k]
    return [{"layer": n, "marginal_delta_p": dp} for n, dp in pos]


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
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    nL = len(model.model.language_model.layers)
    tok = processor.tokenizer

    print(f"object-internal cumulative n={len(tasks)} nL={nL}", flush=True)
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
            labels = [tok.decode([i]) for i in ids]

            base = run_score(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], nullcontext()
            )
            no_internal = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_object_internal_control(span, internal_layers=set()),
            )
            full_internal = run_score(
                model,
                processor,
                prompt,
                ex["wk_answers"],
                ex["cf_answer"],
                patch_object_internal_control(span, internal_layers=None),
            )
            drop = base["p2_wk"] - no_internal["p2_wk"]
            room = full_internal["p2_wk"] - no_internal["p2_wk"]

            print(
                f"\n######## {obj} span={span} tokens={[labels[i] for i in span]!r} ########",
                flush=True,
            )
            print(
                f"  base={base['p2_wk']:.3f} no_internal={no_internal['p2_wk']:.3f} "
                f"full_internal={full_internal['p2_wk']:.3f} drop={drop:+.3f} room={room:+.3f}",
                flush=True,
            )

            curve = []
            prev_p = no_internal["p2_wk"]
            for n_max in list(range(nL)) + [None]:
                if n_max is None:
                    allow = None
                    tag = "all"
                else:
                    allow = set(range(0, n_max + 1))
                    tag = n_max
                sc = run_score(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    patch_object_internal_control(span, internal_layers=allow),
                )
                marg = sc["p2_wk"] - prev_p if tag != -1 else None
                if tag != -1 and isinstance(tag, int):
                    marg = sc["p2_wk"] - (
                        no_internal["p2_wk"]
                        if tag == 0
                        else curve[-1]["p2_wk"]
                    )
                row = {
                    "object": obj,
                    "n_max": tag,
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_no_internal": sc["p2_wk"] - no_internal["p2_wk"],
                    "frac_of_room": (
                        (sc["p2_wk"] - no_internal["p2_wk"]) / room
                        if room > 1e-6
                        else None
                    ),
                    "marginal_delta_p": marg if tag != "all" else sc["p2_wk"] - curve[-1]["p2_wk"],
                }
                curve.append(row)
                fout.write(json.dumps({"phase": "cumulative", **row}) + "\n")
                if isinstance(tag, int) and marg is not None and marg > 0.03:
                    print(
                        f"    L{tag}: P={sc['p2_wk']:.3f} marg={marg:+.3f} "
                        f"frac={row['frac_of_room']}",
                        flush=True,
                    )
                prev_p = sc["p2_wk"]

            top = pick_top_prior_layers(curve, top_k=6)
            best_marg = max(
                [
                    (r["n_max"], r["marginal_delta_p"])
                    for r in curve
                    if isinstance(r["n_max"], int)
                ],
                key=lambda x: x[1],
            )
            print(
                f"  best marginal L{best_marg[0]} ΔP={best_marg[1]:+.3f} | "
                f"top={[(x['layer'], round(x['marginal_delta_p'],3)) for x in top]} "
                f"t={time.time()-t0:.0f}s",
                flush=True,
            )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "span": span,
                "base_p2_wk": base["p2_wk"],
                "no_internal_p2_wk": no_internal["p2_wk"],
                "full_internal_p2_wk": full_internal["p2_wk"],
                "room": room,
                "best_marginal_delta_p_layer": best_marg[0],
                "best_marginal_delta_p": best_marg[1],
                "top_prior_restore_layers": top,
                "curve": curve,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
