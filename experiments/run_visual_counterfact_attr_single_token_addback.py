#!/usr/bin/env python3
"""Per-task per-attribute single-token add-back.

From iso, open ONE query index (all layers/heads). Rank by ΔP2(WK) vs iso.
Print top-10 per attribute. Score = first-token pairwise WK vs CF.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_color_single_token_addback import (  # noqa: E402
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
from run_visual_counterfact_selective_ko_attribute_battery import (  # noqa: E402
    ATTRIBUTE_BATTERY,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_attr_single_token_addback"
)


def tok_cell(s: str) -> str:
    return s.replace("|", "/").replace("\n", "\\n")


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--top_k", type=int, default=10)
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
    md = [
        "# Per-attribute single-token add-back (top 10)",
        "",
        "From iso, open one query→object link. Rank by ΔP2(WK) vs iso.",
        "",
    ]

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            battery = ATTRIBUTE_BATTERY.get(obj)
            if not battery:
                print(f"SKIP {obj!r}", flush=True)
                continue
            print(f"\n######## {obj} ########", flush=True)
            md.append(f"## {obj}")
            md.append("")
            task_sum = {"object": obj, "attributes": []}

            for spec in battery:
                prompt = spec["prompt"].format(obj=obj)
                ids = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                if not span:
                    raise RuntimeError(f"no span {obj} {spec['id']}")
                roles = find_roles(labels, span)
                all_q = {i for i in range(len(ids)) if i not in set(span)}

                all_open = score_with_allowed(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"], span, all_q
                )
                iso = score_with_allowed(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"], span, set()
                )
                room = all_open["p2_wk"] - iso["p2_wk"]

                rows = []
                for qi in sorted(all_q):
                    sc = score_with_allowed(
                        model,
                        processor,
                        prompt,
                        spec["wk_answers"],
                        spec["cf_answer"],
                        span,
                        {qi},
                    )
                    gain = sc["p2_wk"] - iso["p2_wk"]
                    row = {
                        "query_idx": qi,
                        "token": labels[qi],
                        "role_label": token_role_label(qi, roles, span),
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_iso": gain,
                        "frac_of_room": gain / room if abs(room) > 1e-6 else None,
                        "wk_ok": sc["wk_ok"],
                    }
                    rows.append(row)
                    fout.write(
                        json.dumps({"object": obj, "attr": spec["id"], **row}) + "\n"
                    )
                rows.sort(key=lambda r: -r["delta_vs_iso"])

                print(
                    f"  [{spec['id']:10s}] all_open={all_open['p2_wk']:.3f} "
                    f"iso={iso['p2_wk']:.3f} room={room:.3f}",
                    flush=True,
                )
                for i, r in enumerate(rows[: args.top_k], 1):
                    print(
                        f"    {i:2d} qi={r['query_idx']:2d} {r['token']!r:20s} "
                        f"{r['role_label']:16s} P={r['p2_wk']:.3f} "
                        f"Δ={r['delta_vs_iso']:+.3f} frac={r['frac_of_room'] or 0:.2f}",
                        flush=True,
                    )

                rec = {
                    "id": spec["id"],
                    "prompt": prompt,
                    "all_open_p2_wk": all_open["p2_wk"],
                    "iso_p2_wk": iso["p2_wk"],
                    "room": room,
                    "roles": roles,
                    "ranked_addbacks": rows,
                }
                task_sum["attributes"].append(rec)

                md.append(
                    f"### {spec['id']}  (all_open={all_open['p2_wk']:.3f}, "
                    f"iso={iso['p2_wk']:.3f}, room={room:.3f})"
                )
                md.append("")
                md.append(f"`{prompt}`")
                md.append("")
                md.append("| rank | qi | token | role | P(WK) | Δ vs iso | frac |")
                md.append("|------|-----|-------|------|-------|----------|------|")
                for i, r in enumerate(rows[: args.top_k], 1):
                    frac = f"{r['frac_of_room']:.2f}" if r["frac_of_room"] is not None else "—"
                    md.append(
                        f"| {i} | {r['query_idx']} | {tok_cell(r['token'])} | "
                        f"{r['role_label']} | {r['p2_wk']:.3f} | "
                        f"{r['delta_vs_iso']:+.3f} | {frac} |"
                    )
                md.append("")

            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    (args.out_dir / "summary.md").write_text("\n".join(md))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
