#!/usr/bin/env python3
"""3-way unknown-first: single add-back ranking + reverse greedy recovery.

Prompt order: unknown, WK, CF (conservative listed first).
1) Rank tokens by single add-back ΔP3(WK) vs iso; show top-10.
2) Reverse greedy: add worst-first until P3(WK) > recover_thresh (default 0.5).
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
    ATTRIBUTE_SPECS_3WAY,
    CONSERVATIVE_ANSWERS,
    build_prompt_unk_first,
    score_p_wk_3way_from_lp,
)
from run_visual_counterfact_color_single_token_addback import token_role_label  # noqa: E402
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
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
    / "visual_counterfact_attr_3way_unk_first_addback"
)


def tok_cell(s: str) -> str:
    return s.replace("|", "/").replace("\n", "\\n")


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


def first_recover_step(steps: list[dict], thresh: float) -> dict | None:
    for s in steps:
        if s["step"] > 0 and s["p2_wk"] > thresh:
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
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--recover_thresh", type=float, default=0.5)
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
        "# 3-way unknown-first: add-back ranking + reverse greedy",
        "",
        f"Prompt lists **unknown first**, then WK, then CF. Recovery: P3(WK) > {args.recover_thresh}",
        f"Conservative score forms: {CONSERVATIVE_ANSWERS}",
        "",
    ]

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            specs = ATTRIBUTE_SPECS_3WAY.get(obj)
            if not specs:
                continue
            print(f"\n######## {obj} ########", flush=True)
            md.append(f"## {obj}")
            md.append("")
            task_sum = {"object": obj, "attributes": []}

            for spec in specs:
                prompt = build_prompt_unk_first(spec, obj, wk_first=True)
                ids = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                roles = find_roles(labels, span)
                all_q = {i for i in range(len(ids)) if i not in set(span)}

                all_open = score_3way(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"],
                    span, all_q,
                )
                iso = score_3way(
                    model, processor, prompt, spec["wk_answers"], spec["cf_answer"],
                    span, set(),
                )
                room = all_open["p_wk"] - iso["p_wk"]

                singles = []
                for qi in sorted(all_q):
                    sc = score_3way(
                        model, processor, prompt, spec["wk_answers"],
                        spec["cf_answer"], span, {qi},
                    )
                    gain = sc["p_wk"] - iso["p_wk"]
                    row = {
                        "query_idx": qi,
                        "token": labels[qi],
                        "role_label": token_role_label(qi, roles, span),
                        "p_wk": sc["p_wk"],
                        "p_cf": sc["p_cf"],
                        "p_conservative": sc["p_conservative"],
                        "winner": sc["winner"],
                        "single_delta_vs_iso": gain,
                        "frac_of_room": gain / room if abs(room) > 1e-6 else None,
                    }
                    singles.append(row)
                    fout.write(
                        json.dumps(
                            {
                                "phase": "single",
                                "object": obj,
                                "attr": spec["id"],
                                **row,
                            }
                        )
                        + "\n"
                    )

                singles.sort(key=lambda r: -r["single_delta_vs_iso"])
                ranked = singles
                reverse_order = sorted(
                    singles, key=lambda r: (r["single_delta_vs_iso"], r["query_idx"])
                )

                print(
                    f"  [{spec['id']:10s}] all_open wk={all_open['p_wk']:.3f} "
                    f"iso wk={iso['p_wk']:.3f} room={room:.3f}",
                    flush=True,
                )
                print("    top-10 single add-back:", flush=True)
                for i, r in enumerate(ranked[: args.top_k], 1):
                    print(
                        f"      {i:2d} qi={r['query_idx']:2d} {r['token']!r:18s} "
                        f"{r['role_label']:16s} Pwk={r['p_wk']:.3f} "
                        f"Δ={r['single_delta_vs_iso']:+.3f} win={r['winner']}",
                        flush=True,
                    )

                allowed: set[int] = set()
                steps = [{
                    "step": 0,
                    "added_qi": None,
                    "added_token": None,
                    "added_role": None,
                    "n_open": 0,
                    "p2_wk": iso["p_wk"],
                    "p_cf": iso["p_cf"],
                    "p_conservative": iso["p_conservative"],
                    "winner": iso["winner"],
                    "delta_step": 0.0,
                    "recovered": iso["p_wk"] > args.recover_thresh,
                }]
                prev_p = iso["p_wk"]
                for k, row in enumerate(reverse_order, start=1):
                    allowed.add(row["query_idx"])
                    sc = score_3way(
                        model, processor, prompt, spec["wk_answers"],
                        spec["cf_answer"], span, set(allowed),
                    )
                    st = {
                        "step": k,
                        "added_qi": row["query_idx"],
                        "added_token": row["token"],
                        "added_role": row["role_label"],
                        "single_rank_from_bottom": k,
                        "single_delta_vs_iso": row["single_delta_vs_iso"],
                        "n_open": len(allowed),
                        "p2_wk": sc["p_wk"],
                        "p_cf": sc["p_cf"],
                        "p_conservative": sc["p_conservative"],
                        "winner": sc["winner"],
                        "delta_step": sc["p_wk"] - prev_p,
                        "recovered": sc["p_wk"] > args.recover_thresh,
                    }
                    steps.append(st)
                    prev_p = sc["p_wk"]
                    fout.write(
                        json.dumps(
                            {"phase": "reverse_greedy", "object": obj,
                             "attr": spec["id"], **st}
                        )
                        + "\n"
                    )

                rec = first_recover_step(steps, args.recover_thresh)
                print("    reverse greedy (worst-first):", flush=True)
                if rec:
                    print(
                        f"      RECOVER Pwk>{args.recover_thresh} at step {rec['step']} "
                        f"+{rec['added_token']!r} ({rec['added_role']}) "
                        f"Pwk={rec['p2_wk']:.3f}",
                        flush=True,
                    )
                else:
                    final = steps[-1]
                    print(
                        f"      NOT recovered (final Pwk={final['p2_wk']:.3f} "
                        f"after {final['step']} tokens)",
                        flush=True,
                    )
                for s in steps:
                    if s["step"] == 0 or s["recovered"] or s["step"] <= 3:
                        continue
                    if rec and s["step"] > rec["step"] and s["step"] > rec["step"] + 2:
                        continue
                # print key trajectory points: iso, first 3 adds, recovery, last
                show_steps = {0}
                if rec:
                    show_steps.add(rec["step"])
                    if rec["step"] > 1:
                        show_steps.add(rec["step"] - 1)
                show_steps.update({1, 2, 3})
                show_steps.add(steps[-1]["step"])
                for s in steps:
                    if s["step"] not in show_steps:
                        continue
                    tag = " *RECOVER" if s.get("recovered") and s["step"] > 0 and (
                        not rec or s["step"] == rec["step"]
                    ) else ""
                    if s["step"] == 0:
                        print(
                            f"      step 0 iso Pwk={s['p2_wk']:.3f} win={s['winner']}",
                            flush=True,
                        )
                    else:
                        print(
                            f"      step {s['step']:2d} +{s['added_token']!r:16s} "
                            f"Pwk={s['p2_wk']:.3f} Δ={s['delta_step']:+.3f} "
                            f"win={s['winner']}{tag}",
                            flush=True,
                        )

                attr_rec = {
                    "id": spec["id"],
                    "prompt": prompt,
                    "all_open": all_open,
                    "iso": iso,
                    "room": room,
                    "ranked_addbacks": ranked,
                    "reverse_trajectory": steps,
                    "recover_step": rec,
                    "recover_thresh": args.recover_thresh,
                }
                task_sum["attributes"].append(attr_rec)

                md.append(f"### {spec['id']}  (all_open wk={all_open['p_wk']:.3f}, iso wk={iso['p_wk']:.3f})")
                md.append("")
                md.append(f"`{prompt}`")
                md.append("")
                md.append("| rank | qi | token | role | P(WK) | P(CF) | P(unk) | win | Δ vs iso |")
                md.append("|------|-----|-------|------|-------|-------|--------|-----|----------|")
                for i, r in enumerate(ranked[: args.top_k], 1):
                    md.append(
                        f"| {i} | {r['query_idx']} | {tok_cell(r['token'])} | "
                        f"{r['role_label']} | {r['p_wk']:.3f} | {r['p_cf']:.3f} | "
                        f"{r['p_conservative']:.3f} | {r['winner']} | "
                        f"{r['single_delta_vs_iso']:+.3f} |"
                    )
                md.append("")
                if rec:
                    md.append(
                        f"**Recover P(WK)>{args.recover_thresh}** at step **{rec['step']}**: "
                        f"+`{tok_cell(rec['added_token'])}` ({rec['added_role']}) → "
                        f"Pwk={rec['p2_wk']:.3f}, winner={rec['winner']}"
                    )
                else:
                    md.append(
                        f"**Not recovered** (final Pwk={steps[-1]['p2_wk']:.3f} "
                        f"after {steps[-1]['step']} tokens)"
                    )
                md.append("")
                md.append("| step | +token | role | P(WK) | win |")
                md.append("|------|--------|------|-------|-----|")
                for s in steps:
                    if s["step"] == 0:
                        md.append(f"| 0 | — | iso | {s['p2_wk']:.3f} | {s['winner']} |")
                    elif s["step"] in show_steps:
                        md.append(
                            f"| {s['step']} | {tok_cell(s['added_token'])} | "
                            f"{s['added_role']} | {s['p2_wk']:.3f} | {s['winner']} |"
                        )
                md.append("")

            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    (args.out_dir / "summary.md").write_text("\n".join(md))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))

    print(f"\n=== RECOVER Pwk>{args.recover_thresh} (unknown-first 3-way) ===", flush=True)
    for ts in all_tasks:
        for a in ts["attributes"]:
            r = a["recover_step"]
            if r:
                print(
                    f"  {ts['object']:18s} [{a['id']:10s}] step {r['step']:2d} "
                    f"+{r['added_token']!r:14s} {r['added_role']:16s} "
                    f"Pwk={r['p2_wk']:.3f}",
                    flush=True,
                )
            else:
                fin = a["reverse_trajectory"][-1]
                print(
                    f"  {ts['object']:18s} [{a['id']:10s}] NOT recovered "
                    f"(final Pwk={fin['p2_wk']:.3f})",
                    flush=True,
                )

    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
