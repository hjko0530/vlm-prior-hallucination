#!/usr/bin/env python3
"""Leave-one-out token block: which query→object link drops color prior most?

Base: object→out blocked; all non-object queries may read object (all layers/heads).
Trial: block ONE query index from reading object; others unchanged.
Rank tokens by ΔP(WK) = base - trial on color prompt (no image mention).

Also reports iso (no queries read object) for reference.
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

from run_visual_counterfact_easy_cumulative_layer_open import (  # noqa: E402
    ALL_ROLES,
    find_roles,
)
from run_visual_counterfact_easy_imstart_head_knockout import score_p_wk_from_lp  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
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
    / "visual_counterfact_color_single_token_block"
)

COLOR_PROMPT = "What color is this {obj}? Answer with one color word."


def token_role_label(qi: int, roles: dict, span: list[int]) -> str:
    obj_end = max(span)
    for name in ALL_ROLES:
        if roles.get(name) == qi:
            return name
    if qi < min(span):
        return "left_context"
    if qi <= obj_end:
        return "object_adjacent"
    return "content_right"


@torch.no_grad()
def score_with_allowed(
    model, processor, prompt, wk_answers, cf_answer, span, allowed: set[int] | None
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
    return score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)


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
    tok = processor.tokenizer

    all_tasks = []
    t0 = time.time()

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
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

            base = score_with_allowed(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, all_q
            )
            iso = score_with_allowed(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, set()
            )
            room = base["p2_wk"] - iso["p2_wk"]

            print(f"\n######## {obj} ########", flush=True)
            print(
                f"  base={base['p2_wk']:.3f} iso={iso['p2_wk']:.3f} room={room:.3f}",
                flush=True,
            )

            rows = []
            for qi in sorted(all_q):
                trial = all_q - {qi}
                sc = score_with_allowed(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    span,
                    trial,
                )
                drop = base["p2_wk"] - sc["p2_wk"]
                row = {
                    "object": obj,
                    "query_idx": qi,
                    "token": labels[qi],
                    "role_label": token_role_label(qi, roles, span),
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_base": drop,
                    "frac_of_room": drop / room if room > 1e-6 else None,
                    "wk_ok": sc["wk_ok"],
                }
                rows.append(row)
                fout.write(json.dumps(row) + "\n")

            rows.sort(key=lambda r: -r["delta_vs_base"])
            print("  top-10 block (max color drop):", flush=True)
            for r in rows[:10]:
                print(
                    f"    qi={r['query_idx']:2d} {r['token']!r:20s} "
                    f"{r['role_label']:16s} P={r['p2_wk']:.3f} "
                    f"Δ={r['delta_vs_base']:+.3f} frac={r['frac_of_room'] or 0:.2f}",
                    flush=True,
                )

            task_sum = {
                "object": obj,
                "prompt": prompt,
                "base_p2_wk": base["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "room": room,
                "roles": roles,
                "ranked_blocks": rows,
                "best_block": rows[0] if rows else None,
            }
            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    lines = [
        "# Color prior: leave-one-out token→object block",
        "",
        "Base: all non-object queries read object. Trial: block one query index.",
        f'Prompt: `{COLOR_PROMPT}`',
        "",
    ]
    for ts in all_tasks:
        lines.append(f"## {ts['object']} (base={ts['base_p2_wk']:.3f}, iso={ts['iso_p2_wk']:.3f})")
        lines.append("")
        lines.append("| rank | qi | token | label | P after block | ΔP | frac room |")
        lines.append("|------|-----|-------|-------|---------------|-----|-----------|")
        for i, r in enumerate(ts["ranked_blocks"][:12], 1):
            frac = f"{r['frac_of_room']:.2f}" if r["frac_of_room"] is not None else "—"
            tok_s = r["token"].replace("|", "/").replace("\n", "\\n")
            lines.append(
                f"| {i} | {r['query_idx']} | {tok_s} | {r['role_label']} | "
                f"{r['p2_wk']:.3f} | {r['delta_vs_base']:+.3f} | {frac} |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))

    print("\n=== BEST SINGLE BLOCK PER TASK ===", flush=True)
    for ts in all_tasks:
        b = ts["best_block"]
        print(
            f"  {ts['object']:18s} block qi={b['query_idx']:2d} {b['token']!r:16s} "
            f"{b['role_label']:16s} Δ={b['delta_vs_base']:+.3f} "
            f"→P={b['p2_wk']:.3f}",
            flush=True,
        )

    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
