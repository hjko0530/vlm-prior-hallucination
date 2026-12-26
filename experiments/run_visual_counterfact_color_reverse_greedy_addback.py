#!/usr/bin/env python3
"""Reverse greedy add-back: add tokens worst-first until color prior returns.

1) Rank non-object queries by single-token add-back gain (vs iso).
2) Greedy cumulative: start iso, add tokens from lowest rank upward.
3) Report full trajectory + first step prior 'returns'.

'Returns' thresholds (all reported):
  - P(WK) >= all_open - 0.01
  - frac_of_room >= 0.95
  - wk_ok (P(WK) > P(CF))
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_color_single_token_addback import (  # noqa: E402
    COLOR_PROMPT,
    score_with_allowed,
    token_role_label,
)
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)
from run_visual_counterfact_prior_leak_token_addback import find_token_span  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_color_reverse_greedy_addback"
)


def first_step(steps: list[dict], key: str) -> dict | None:
    for s in steps:
        if s.get(key):
            return s
    return None


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--all_open_eps", type=float, default=0.01)
    p.add_argument("--frac_room_thresh", type=float, default=0.95)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    all_tasks = []
    t0 = time.time()

    with (args.out_dir / "trajectory.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            prompt = COLOR_PROMPT.format(obj=obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)[
                "input_ids"
            ][0].tolist()
            labels = [tok.decode([i]) for i in ids]
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"no span for {obj}")
            roles = find_roles(labels, span)

            obj_set = set(span)
            all_q = {i for i in range(len(ids)) if i not in obj_set}

            all_open = score_with_allowed(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, all_q
            )
            iso = score_with_allowed(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, set()
            )
            room = all_open["p2_wk"] - iso["p2_wk"]

            singles = []
            for qi in sorted(all_q):
                sc = score_with_allowed(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    span,
                    {qi},
                )
                gain = sc["p2_wk"] - iso["p2_wk"]
                singles.append(
                    {
                        "query_idx": qi,
                        "token": labels[qi],
                        "role_label": token_role_label(qi, roles, span),
                        "single_p2_wk": sc["p2_wk"],
                        "single_delta_vs_iso": gain,
                    }
                )

            singles.sort(key=lambda r: (r["single_delta_vs_iso"], r["query_idx"]))
            reverse_order = singles

            allowed: set[int] = set()
            steps = []
            prev_p = iso["p2_wk"]

            step0 = {
                "step": 0,
                "added_qi": None,
                "added_token": None,
                "added_role": None,
                "single_rank_from_bottom": None,
                "single_delta_vs_iso": None,
                "n_open": 0,
                "p2_wk": iso["p2_wk"],
                "delta_vs_iso": 0.0,
                "delta_step": 0.0,
                "frac_of_room": 0.0,
                "wk_ok": iso["wk_ok"],
                "near_all_open": iso["p2_wk"] >= all_open["p2_wk"] - args.all_open_eps,
                "frac_room_ok": False,
            }
            steps.append(step0)
            fout.write(json.dumps({"object": obj, **step0}) + "\n")

            for k, row in enumerate(reverse_order, start=1):
                allowed.add(row["query_idx"])
                sc = score_with_allowed(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    span,
                    set(allowed),
                )
                gain = sc["p2_wk"] - iso["p2_wk"]
                frac = gain / room if room > 1e-6 else 0.0
                st = {
                    "step": k,
                    "added_qi": row["query_idx"],
                    "added_token": row["token"],
                    "added_role": row["role_label"],
                    "single_rank_from_bottom": k,
                    "single_delta_vs_iso": row["single_delta_vs_iso"],
                    "n_open": len(allowed),
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_iso": gain,
                    "delta_step": sc["p2_wk"] - prev_p,
                    "frac_of_room": frac,
                    "wk_ok": sc["wk_ok"],
                    "near_all_open": sc["p2_wk"]
                    >= all_open["p2_wk"] - args.all_open_eps,
                    "frac_room_ok": frac >= args.frac_room_thresh,
                }
                steps.append(st)
                fout.write(json.dumps({"object": obj, **st}) + "\n")
                prev_p = sc["p2_wk"]

            recover_wk = first_step(steps[1:], "wk_ok")
            recover_frac = first_step(steps[1:], "frac_room_ok")
            recover_all = first_step(steps[1:], "near_all_open")

            print(f"\n######## {obj} ########", flush=True)
            print(
                f"  all_open={all_open['p2_wk']:.3f} iso={iso['p2_wk']:.3f} room={room:.3f}",
                flush=True,
            )
            print("  reverse greedy trajectory (worst-first add):", flush=True)
            for s in steps:
                if s["step"] == 0:
                    print(
                        f"    step 0  (iso)              P={s['p2_wk']:.3f} "
                        f"frac={s['frac_of_room']:.2f}",
                        flush=True,
                    )
                else:
                    print(
                        f"    step {s['step']:2d} +qi={s['added_qi']:2d} "
                        f"{s['added_token']!r:16s} {s['added_role']:16s} "
                        f"P={s['p2_wk']:.3f} Δstep={s['delta_step']:+.3f} "
                        f"frac={s['frac_of_room']:.2f}"
                        f"{' *wk' if s['wk_ok'] and not steps[s['step']-1]['wk_ok'] else ''}"
                        f"{' *95%' if s['frac_room_ok'] and not steps[s['step']-1]['frac_room_ok'] else ''}"
                        f"{' *all' if s['near_all_open'] and not steps[s['step']-1]['near_all_open'] else ''}",
                        flush=True,
                    )

            task_sum = {
                "object": obj,
                "prompt": prompt,
                "all_open_p2_wk": all_open["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "room": room,
                "reverse_order": reverse_order,
                "trajectory": steps,
                "recover_wk_ok": recover_wk,
                "recover_frac_95": recover_frac,
                "recover_near_all_open": recover_all,
            }
            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    md = [
        "# Color prior: reverse greedy add-back (worst rank first)",
        "",
        f"Prompt: `{COLOR_PROMPT}`",
        "",
        f"Recovery: wk_ok | frac≥{args.frac_room_thresh} | P≥all_open-{args.all_open_eps}",
        "",
    ]
    for ts in all_tasks:
        md.append(
            f"## {ts['object']} (all_open={ts['all_open_p2_wk']:.3f}, iso={ts['iso_p2_wk']:.3f})"
        )
        md.append("")
        for tag, rec in (
            ("wk_ok", ts["recover_wk_ok"]),
            (f"frac≥{args.frac_room_thresh}", ts["recover_frac_95"]),
            (f"P≥all_open-{args.all_open_eps}", ts["recover_near_all_open"]),
        ):
            if rec:
                md.append(
                    f"- **{tag}** at step {rec['step']}: +`{rec['added_token']}` "
                    f"({rec['added_role']}, qi={rec['added_qi']}) → P={rec['p2_wk']:.3f}"
                )
            else:
                md.append(f"- **{tag}**: not reached")
        md.append("")
        md.append("| step | +qi | token | role | single Δ | P(WK) | Δstep | frac |")
        md.append("|------|-----|-------|------|----------|-------|-------|------|")
        for s in ts["trajectory"]:
            if s["step"] == 0:
                md.append(
                    f"| 0 | — | — | iso | — | {s['p2_wk']:.3f} | — | 0.00 |"
                )
            else:
                tok_s = s["added_token"].replace("|", "/").replace("\n", "\\n")
                md.append(
                    f"| {s['step']} | {s['added_qi']} | {tok_s} | {s['added_role']} | "
                    f"{s['single_delta_vs_iso']:+.3f} | {s['p2_wk']:.3f} | "
                    f"{s['delta_step']:+.3f} | {s['frac_of_room']:.2f} |"
                )
        md.append("")

    (args.out_dir / "summary.md").write_text("\n".join(md))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))

    print("\n=== PRIOR RECOVERY (worst-first greedy) ===", flush=True)
    for ts in all_tasks:
        print(f"  {ts['object']}:", flush=True)
        for tag, rec in (
            ("wk_ok", ts["recover_wk_ok"]),
            ("frac≥0.95", ts["recover_frac_95"]),
            ("near_all_open", ts["recover_near_all_open"]),
        ):
            if rec:
                print(
                    f"    {tag:14s} step {rec['step']:2d} +{rec['added_token']!r:12s} "
                    f"{rec['added_role']:16s} P={rec['p2_wk']:.3f}",
                    flush=True,
                )
            else:
                print(f"    {tag:14s} NOT reached", flush=True)

    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
