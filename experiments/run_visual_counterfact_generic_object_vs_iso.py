#!/usr/bin/env python3
"""Replace named object with generic 'object'; compare to named iso.

For each attribute prompt:
  named_all_open — named prompt, all non-object queries read object
  named_iso      — named prompt, nobody reads object
  generic_open   — same prompt with {obj} -> 'object', all non-span queries read span
  generic_iso    — generic prompt, nobody reads 'object' span

Score = first-token pairwise P2(WK vs CF), same as other add-back runs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_color_single_token_addback import score_with_allowed  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)
from run_visual_counterfact_prior_leak_token_addback import find_token_span  # noqa: E402
from run_visual_counterfact_selective_ko_attribute_battery import (  # noqa: E402
    ATTRIBUTE_BATTERY,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_generic_object_vs_iso"
)

GENERIC = "object"


def score_prompt(model, processor, prompt, wk, cf, noun: str):
    ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][0].tolist()
    tok = processor.tokenizer
    labels = [tok.decode([i]) for i in ids]
    span = find_token_span(tok, ids, noun)
    if not span:
        raise RuntimeError(f"no span for {noun!r} in {prompt!r} tokens={labels}")
    all_q = {i for i in range(len(ids)) if i not in set(span)}
    opened = score_with_allowed(model, processor, prompt, wk, cf, span, all_q)
    iso = score_with_allowed(model, processor, prompt, wk, cf, span, set())
    return {
        "prompt": prompt,
        "span": span,
        "span_tokens": [labels[i] for i in span],
        "open_p2_wk": opened["p2_wk"],
        "iso_p2_wk": iso["p2_wk"],
        "open_wk_ok": opened["wk_ok"],
        "iso_wk_ok": iso["wk_ok"],
    }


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

    all_tasks = []
    t0 = time.time()
    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            battery = ATTRIBUTE_BATTERY.get(obj)
            if not battery:
                print(f"SKIP {obj!r}", flush=True)
                continue
            print(f"\n######## {obj} ########", flush=True)
            task_sum = {"object": obj, "attributes": []}
            for spec in battery:
                named = spec["prompt"].format(obj=obj)
                generic = spec["prompt"].format(obj=GENERIC)
                nsc = score_prompt(
                    model, processor, named, spec["wk_answers"], spec["cf_answer"], obj
                )
                gsc = score_prompt(
                    model,
                    processor,
                    generic,
                    spec["wk_answers"],
                    spec["cf_answer"],
                    GENERIC,
                )
                rec = {
                    "id": spec["id"],
                    "named": nsc,
                    "generic": gsc,
                    "generic_open_minus_named_iso": gsc["open_p2_wk"] - nsc["iso_p2_wk"],
                    "generic_iso_minus_named_iso": gsc["iso_p2_wk"] - nsc["iso_p2_wk"],
                }
                task_sum["attributes"].append(rec)
                fout.write(json.dumps({"object": obj, "attr": spec["id"], **rec}) + "\n")
                print(
                    f"  [{spec['id']:10s}] named_open={nsc['open_p2_wk']:.3f} "
                    f"named_iso={nsc['iso_p2_wk']:.3f} | "
                    f"gen_open={gsc['open_p2_wk']:.3f} gen_iso={gsc['iso_p2_wk']:.3f} "
                    f"Δ(gen_open-named_iso)={rec['generic_open_minus_named_iso']:+.3f}",
                    flush=True,
                )
            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(task_sum, indent=2))

    lines = [
        "# Generic `object` vs named iso",
        "",
        "Same first-token P2(WK vs CF). Named iso = name present but unread. "
        "Generic = name replaced by `object`.",
        "",
    ]
    for ts in all_tasks:
        lines.append(f"## {ts['object']}")
        lines.append("")
        lines.append(
            "| attr | named_open | **named_iso** | **generic_open** | generic_iso | Δ gen_open−named_iso |"
        )
        lines.append(
            "|------|------------|---------------|------------------|-------------|----------------------|"
        )
        for a in ts["attributes"]:
            lines.append(
                f"| {a['id']} | {a['named']['open_p2_wk']:.3f} | "
                f"**{a['named']['iso_p2_wk']:.3f}** | "
                f"**{a['generic']['open_p2_wk']:.3f}** | "
                f"{a['generic']['iso_p2_wk']:.3f} | "
                f"{a['generic_open_minus_named_iso']:+.3f} |"
            )
        lines.append("")
    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
