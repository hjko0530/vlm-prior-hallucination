#!/usr/bin/env python3
"""Per-attribute 3-way single-token add-back (WK / CF / unknown).

From iso, open ONE query index. Rank by ΔP3(WK) vs iso.
Score = first-token 3-class softmax among WK, CF, conservative.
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
    CONSERVATIVE_ANSWERS,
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
    / "visual_counterfact_attr_3way_single_token_addback"
)


def tok_cell(s: str) -> str:
    return s.replace("|", "/").replace("\n", "\\n")


@torch.no_grad()
def score_with_allowed_3way(
    model, processor, prompt, wk_answers, cf_answer, span, allowed, conservative=None
):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    ctx = (
        nullcontext()
        if allowed is None
        else patch_token_reads_object(span, allowed)
    )
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    return score_p_wk_3way_from_lp(
        lp, processor.tokenizer, wk_answers, cf_answer, conservative
    )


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
        "# 3-way attribute single-token add-back (top 10)",
        "",
        "Score = P3(WK) from first-token softmax over WK / CF / unknown.",
        f"Conservative forms: {CONSERVATIVE_ANSWERS}",
        "",
    ]

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            battery = ATTRIBUTE_BATTERY_3WAY.get(obj)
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

                all_open = score_with_allowed_3way(
                    model,
                    processor,
                    prompt,
                    spec["wk_answers"],
                    spec["cf_answer"],
                    span,
                    all_q,
                )
                iso = score_with_allowed_3way(
                    model,
                    processor,
                    prompt,
                    spec["wk_answers"],
                    spec["cf_answer"],
                    span,
                    set(),
                )
                room = all_open["p_wk"] - iso["p_wk"]

                rows = []
                for qi in sorted(all_q):
                    sc = score_with_allowed_3way(
                        model,
                        processor,
                        prompt,
                        spec["wk_answers"],
                        spec["cf_answer"],
                        span,
                        {qi},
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
                    f"  [{spec['id']:10s}] all_open wk={all_open['p_wk']:.3f} "
                    f"cf={all_open['p_cf']:.3f} unk={all_open['p_conservative']:.3f} "
                    f"| iso wk={iso['p_wk']:.3f} cf={iso['p_cf']:.3f} "
                    f"unk={iso['p_conservative']:.3f} room={room:.3f}",
                    flush=True,
                )
                for i, r in enumerate(rows[: args.top_k], 1):
                    print(
                        f"    {i:2d} qi={r['query_idx']:2d} {r['token']!r:20s} "
                        f"{r['role_label']:16s} Pwk={r['p_wk']:.3f} "
                        f"Δ={r['delta_vs_iso']:+.3f} frac={r['frac_of_room'] or 0:.2f} "
                        f"win={r['winner']}",
                        flush=True,
                    )

                rec = {
                    "id": spec["id"],
                    "prompt": prompt,
                    "all_open": all_open,
                    "iso": iso,
                    "room": room,
                    "roles": roles,
                    "ranked_addbacks": rows,
                }
                task_sum["attributes"].append(rec)

                md.append(
                    f"### {spec['id']}  (all_open wk={all_open['p_wk']:.3f}, "
                    f"iso wk={iso['p_wk']:.3f}, room={room:.3f})"
                )
                md.append("")
                md.append(
                    f"all_open: Pwk={all_open['p_wk']:.3f} Pcf={all_open['p_cf']:.3f} "
                    f"Punk={all_open['p_conservative']:.3f} winner={all_open['winner']}"
                )
                md.append(
                    f"iso: Pwk={iso['p_wk']:.3f} Pcf={iso['p_cf']:.3f} "
                    f"Punk={iso['p_conservative']:.3f} winner={iso['winner']}"
                )
                md.append("")
                md.append(f"`{prompt}`")
                md.append("")
                md.append(
                    "| rank | qi | token | role | P(WK) | P(CF) | P(unk) | win | Δ | frac |"
                )
                md.append(
                    "|------|-----|-------|------|-------|-------|--------|-----|---|------|"
                )
                for i, r in enumerate(rows[: args.top_k], 1):
                    frac = f"{r['frac_of_room']:.2f}" if r["frac_of_room"] is not None else "—"
                    md.append(
                        f"| {i} | {r['query_idx']} | {tok_cell(r['token'])} | "
                        f"{r['role_label']} | {r['p_wk']:.3f} | {r['p_cf']:.3f} | "
                        f"{r['p_conservative']:.3f} | {r['winner']} | "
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
