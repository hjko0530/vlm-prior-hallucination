#!/usr/bin/env python3
"""3-way option-order control: WK-first vs CF-first prompts.

If flipping order makes winner follow first listed option → positional habit.
If WK probability stays high under all_open with CF first → object-name bias.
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

from attribute_battery_3way import (  # noqa: E402
    ATTRIBUTE_BATTERY_3WAY,
    ATTRIBUTE_BATTERY_3WAY_CF_FIRST,
    ATTRIBUTE_SPECS_3WAY,
    build_prompt,
    first_option_token,
    score_p_wk_3way_from_lp,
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
    patch_token_reads_object,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_attr_3way_order_swap"
)


@torch.no_grad()
def score_3way(model, processor, prompt, wk, cf, span, allowed):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    ctx = (
        nullcontext()
        if allowed is None
        else patch_token_reads_object(span, allowed)
    )
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    return score_p_wk_3way_from_lp(lp, processor.tokenizer, wk, cf)


def diagnose(wk_first_rec: dict, cf_first_rec: dict) -> str:
    wf_o = wk_first_rec["all_open"]
    cf_o = cf_first_rec["all_open"]
    if wf_o["winner"] == "conservative" or cf_o["winner"] == "conservative":
        if wf_o["winner"] == "conservative" and cf_o["winner"] == "conservative":
            return "conservative_dominant"
    if wf_o["winner"] == "wk" and cf_o["winner"] == "wk":
        return "wk_bias_stable"
    if wf_o["winner"] == "wk" and cf_o["winner"] == "cf":
        return "positional_first_option"
    if wf_o["winner"] == "cf" and cf_o["winner"] == "wk":
        return "anti_positional"
    if wf_o["winner"] == cf_o["winner"]:
        return f"same_winner_{wf_o['winner']}"
    return "mixed"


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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    all_rows = []
    t0 = time.time()

    for t in task_specs:
        ex = examples[t["row_idx"]]
        obj = ex["object"]
        specs = ATTRIBUTE_SPECS_3WAY.get(obj)
        if not specs:
            continue
        print(f"\n######## {obj} ########", flush=True)
        for spec in specs:
            prompt_wk = build_prompt(spec, obj, wk_first=True)
            prompt_cf = build_prompt(spec, obj, wk_first=False)
            ids = build_chat_inputs(model, processor, prompt_wk, None, None)[
                "input_ids"
            ][0].tolist()
            span = find_token_span(processor.tokenizer, ids, obj)
            all_q = {i for i in range(len(ids)) if i not in set(span)}

            rec = {"object": obj, "id": spec["id"], "wk_option": spec["wk_option"],
                   "cf_option": spec["cf_option"]}
            for order_name, prompt in (("wk_first", prompt_wk), ("cf_first", prompt_cf)):
                iso = score_3way(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"],
                    span, set(),
                )
                opn = score_3way(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"],
                    span, all_q,
                )
                rec[order_name] = {
                    "prompt": prompt,
                    "first_listed": first_option_token(spec, wk_first=(order_name == "wk_first")),
                    "iso": iso,
                    "all_open": opn,
                }

            rec["diagnosis"] = diagnose(rec["wk_first"], rec["cf_first"])
            all_rows.append(rec)

            wf, cf = rec["wk_first"], rec["cf_first"]
            print(f"  [{spec['id']:10s}] {rec['diagnosis']}", flush=True)
            print(
                f"    wk_first  all_open wk={wf['all_open']['p_wk']:.3f} "
                f"cf={wf['all_open']['p_cf']:.3f} unk={wf['all_open']['p_conservative']:.3f} "
                f"win={wf['all_open']['winner']} | iso win={wf['iso']['winner']}",
                flush=True,
            )
            print(
                f"    cf_first  all_open wk={cf['all_open']['p_wk']:.3f} "
                f"cf={cf['all_open']['p_cf']:.3f} unk={cf['all_open']['p_conservative']:.3f} "
                f"win={cf['all_open']['winner']} | iso win={cf['iso']['winner']}",
                flush=True,
            )

    lines = [
        "# 3-way option order swap control",
        "",
        "Compare WK-first vs CF-first prompt listing. Scoring still labels WK/CF by semantics.",
        "",
        "Diagnosis:",
        "- **wk_bias_stable**: all_open winner stays WK after swap → object prior",
        "- **positional_first_option**: winner follows first listed option after swap",
        "- **conservative_dominant**: iso or all_open dominated by unknown",
        "",
        "| task | attr | diagnosis | wk1st all (wk/cf/unk/win) | cf1st all (wk/cf/unk/win) | wk1st iso win | cf1st iso win |",
        "|------|------|-----------|---------------------------|---------------------------|---------------|---------------|",
    ]
    for r in all_rows:
        wf, cf = r["wk_first"], r["cf_first"]
        wfa, cfa = wf["all_open"], cf["all_open"]
        lines.append(
            f"| {r['object']} | {r['id']} | {r['diagnosis']} | "
            f"{wfa['p_wk']:.2f}/{wfa['p_cf']:.2f}/{wfa['p_conservative']:.2f}/{wfa['winner']} | "
            f"{cfa['p_wk']:.2f}/{cfa['p_cf']:.2f}/{cfa['p_conservative']:.2f}/{cfa['winner']} | "
            f"{wf['iso']['winner']} | {cf['iso']['winner']} |"
        )

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
