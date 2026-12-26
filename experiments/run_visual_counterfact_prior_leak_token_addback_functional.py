#!/usr/bin/env python3
"""Complement to single-token-from-isolate: open non-functional first.

Previous (Phase C): from full isolate, open ONE query → object.
  Finding: last \\n, asst <|im_start|>, ?, user <|im_end|> restore prior most.

This run: open ALL non-functional queries → object (functional stay blocked),
then open each functional token one-by-one on top of that base.

Asks: are the functional add-backs still large / similar in ranking when the
content tokens are already allowed to read the object?

Also reports leave-one-functional-out (all open except one functional blocked).
"""
from __future__ import annotations

import json
import os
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
    score_p_wk,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_prior_leak_token_addback_functional_on_content"
)

# Same easy-oro tasks as Phase C
DEFAULT_TASKS = [
    {"category": "artifact", "row_idx": 239, "object": "jack-o'-lantern"},
    {"category": "animal", "row_idx": 10, "object": "Gordon setter"},
    {"category": "animal", "row_idx": 74, "object": "black widow"},
    {"category": "animal", "row_idx": 70, "object": "bison"},
    {"category": "food", "row_idx": 8, "object": "French loaf"},
]

# Roles that Phase C ranked high / chat scaffolding after the object.
FUNCTIONAL_ROLE_NAMES = (
    "qmark",
    "user_im_end",
    "post_user_nl",
    "asst_im_start",
    "asst_role",
    "last_nl",
)


def classify_functional(ids: list[int], labels: list[str], span: list[int], tok) -> dict:
    """Map functional role → query index (post-object only; causal)."""
    T = len(ids)
    obj_end = max(span)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    roles: dict[str, int | None] = {r: None for r in FUNCTIONAL_ROLE_NAMES}

    # last token is always assistant trailing \\n (decode position)
    roles["last_nl"] = T - 1

    # '?' immediately after object span (or first '?' after object)
    for i in range(obj_end + 1, T):
        if labels[i].strip() == "?":
            roles["qmark"] = i
            break

    # user <|im_end|> = first im_end after object
    for i in range(obj_end + 1, T):
        if ids[i] == im_end_id:
            roles["user_im_end"] = i
            # following \\n is post_user_nl
            if i + 1 < T and labels[i + 1] == "\n":
                roles["post_user_nl"] = i + 1
            break

    # assistant <|im_start|> = last im_start in sequence
    for i in range(T - 1, obj_end, -1):
        if ids[i] == im_start_id:
            roles["asst_im_start"] = i
            if i + 1 < T and labels[i + 1].strip().lower() == "assistant":
                roles["asst_role"] = i + 1
            break

    return roles


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--tasks_json",
        type=Path,
        default=None,
        help="Optional JSON list of {row_idx, object, category?}",
    )
    p.add_argument(
        "--prev_summary",
        type=Path,
        default=(
            HERE
            / "unclear_experiments_qwen2.5"
            / "object_prior_attn_path"
            / "results"
            / "visual_counterfact_prior_leak_token_addback_easy_oro"
            / "summary.json"
        ),
        help="Phase-C summary for side-by-side Δ comparison",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = DEFAULT_TASKS
    if args.tasks_json:
        task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"], (ex["object"], t["object"])
        tasks.append(
            {
                "category": t.get("category", "unk"),
                "row_idx": t["row_idx"],
                "object": t["object"],
                "ex": ex,
            }
        )

    prev_by_obj = {}
    if args.prev_summary.exists():
        for s in json.loads(args.prev_summary.read_text()):
            prev_by_obj[s["object"]] = {
                r["query_idx"]: r for r in s.get("top_tokens", [])
            }
            # also index full single_token if present in pair_results — top_15 may miss some
            # rebuild from token_labels scan via stored top only; we re-score isolate singles below

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "category": t["category"],
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "setting": "no_img",
                "prompt": "named",
                "protocol": (
                    "base = all non-functional queries → object; "
                    "then open each functional query one-by-one; "
                    "object→out always blocked"
                ),
                "functional_roles": list(FUNCTIONAL_ROLE_NAMES),
            },
            indent=2,
        )
    )

    print(
        f"functional-on-content n={len(tasks)} objects={[t['object'] for t in tasks]}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            cat, obj = t["category"], ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"span missing {obj}")
            T = len(ids)
            labels = [tok.decode([ids[i]]) for i in range(T)]
            non_obj = [i for i in range(T) if i not in set(span)]
            roles = classify_functional(ids, labels, span, tok)
            functional_idxs = sorted(
                {i for i in roles.values() if i is not None and i not in set(span)}
            )
            functional_set = set(functional_idxs)
            content_idxs = [i for i in non_obj if i not in functional_set]
            content_set = set(content_idxs)

            print(f"\n######## {cat}/{obj} T={T} span={span} ########", flush=True)
            print(
                "  functional: "
                + ", ".join(
                    f"{r}=q{roles[r]}:{labels[roles[r]]!r}"
                    if roles[r] is not None
                    else f"{r}=None"
                    for r in FUNCTIONAL_ROLE_NAMES
                ),
                flush=True,
            )
            print(
                f"  n_content_open={len(content_idxs)} n_functional={len(functional_idxs)}",
                flush=True,
            )

            def score(qset, mode="allow_queries"):
                return score_p_wk(
                    model,
                    processor,
                    prompt,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    span,
                    qset if mode != "baseline" else None,
                    mode=mode if mode != "baseline" else "baseline",
                )

            base = score(None, mode="baseline")
            iso = score(set(), mode="isolate")
            drop = base["p2_wk"] - iso["p2_wk"]
            allq = score(set(non_obj))
            content_only = score(content_set)
            func_all = score(functional_set)
            content_plus_all_func = score(content_set | functional_set)

            print(
                f"  REF base={base['p2_wk']:.3f} iso={iso['p2_wk']:.3f} drop={drop:+.3f} "
                f"| all_q={allq['p2_wk']:.3f} content_only={content_only['p2_wk']:.3f} "
                f"func_all={func_all['p2_wk']:.3f} content+all_func={content_plus_all_func['p2_wk']:.3f}",
                flush=True,
            )

            for tag, sc in (
                ("baseline", base),
                ("isolate", iso),
                ("all_queries", allq),
                ("content_only", content_only),
                ("functional_all", func_all),
                ("content_plus_all_functional", content_plus_all_func),
            ):
                fout.write(
                    json.dumps(
                        {
                            "phase": "ref",
                            "category": cat,
                            "object": obj,
                            "config": tag,
                            "p2_wk": sc["p2_wk"],
                        }
                    )
                    + "\n"
                )

            # --- from isolate: single functional (recompute for fair compare) ---
            print("  --- single functional FROM ISOLATE ---", flush=True)
            from_iso = []
            for role in FUNCTIONAL_ROLE_NAMES:
                qi = roles[role]
                if qi is None:
                    continue
                sc = score({qi})
                d = sc["p2_wk"] - iso["p2_wk"]
                prev = (prev_by_obj.get(obj) or {}).get(qi)
                rec = {
                    "phase": "functional_from_isolate",
                    "category": cat,
                    "object": obj,
                    "role": role,
                    "query_idx": qi,
                    "token": labels[qi],
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_isolate": d,
                    "frac_of_drop": d / drop if drop > 1e-6 else None,
                    "prev_phaseC_delta": prev["delta_vs_isolate"] if prev else None,
                }
                from_iso.append(rec)
                fout.write(json.dumps(rec) + "\n")
                print(
                    f"    {role:14s} q{qi:02d} {labels[qi]!r:16s} "
                    f"Δiso={d:+.3f} frac={rec['frac_of_drop']} "
                    f"prevΔ={rec['prev_phaseC_delta']}",
                    flush=True,
                )

            # --- content base + one functional ---
            print("  --- content_only + ONE functional ---", flush=True)
            on_content = []
            content_p = content_only["p2_wk"]
            for role in FUNCTIONAL_ROLE_NAMES:
                qi = roles[role]
                if qi is None:
                    continue
                sc = score(content_set | {qi})
                d_vs_content = sc["p2_wk"] - content_p
                d_vs_iso = sc["p2_wk"] - iso["p2_wk"]
                iso_row = next(r for r in from_iso if r["role"] == role)
                rec = {
                    "phase": "functional_on_content",
                    "category": cat,
                    "object": obj,
                    "role": role,
                    "query_idx": qi,
                    "token": labels[qi],
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_content_only": d_vs_content,
                    "delta_vs_isolate": d_vs_iso,
                    "frac_remaining_gap": (
                        d_vs_content / (base["p2_wk"] - content_p)
                        if (base["p2_wk"] - content_p) > 1e-6
                        else None
                    ),
                    "delta_from_isolate_alone": iso_row["delta_vs_isolate"],
                    # how similar is the incremental gain to the isolate-single gain?
                    "gain_ratio_vs_isolate_single": (
                        d_vs_content / iso_row["delta_vs_isolate"]
                        if abs(iso_row["delta_vs_isolate"]) > 1e-6
                        else None
                    ),
                }
                on_content.append(rec)
                fout.write(json.dumps(rec) + "\n")
                print(
                    f"    {role:14s} q{qi:02d} {labels[qi]!r:16s} "
                    f"P={sc['p2_wk']:.3f} Δcontent={d_vs_content:+.3f} "
                    f"Δiso_alone={iso_row['delta_vs_isolate']:+.3f} "
                    f"ratio={rec['gain_ratio_vs_isolate_single']} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

            # --- leave-one-functional-out ---
            print("  --- leave-one-functional-out (all else open) ---", flush=True)
            loo = []
            for role in FUNCTIONAL_ROLE_NAMES:
                qi = roles[role]
                if qi is None:
                    continue
                qset = set(non_obj) - {qi}
                sc = score(qset)
                d_vs_all = sc["p2_wk"] - allq["p2_wk"]
                rec = {
                    "phase": "leave_one_functional_out",
                    "category": cat,
                    "object": obj,
                    "role": role,
                    "query_idx": qi,
                    "token": labels[qi],
                    "p2_wk": sc["p2_wk"],
                    "delta_vs_all_queries": d_vs_all,
                }
                loo.append(rec)
                fout.write(json.dumps(rec) + "\n")
                print(
                    f"    drop {role:14s} → P={sc['p2_wk']:.3f} "
                    f"ΔvsAll={d_vs_all:+.3f}",
                    flush=True,
                )

            task_sum = {
                "category": cat,
                "object": obj,
                "T": T,
                "span": span,
                "token_labels": labels,
                "roles": {k: roles[k] for k in FUNCTIONAL_ROLE_NAMES},
                "content_idxs": content_idxs,
                "functional_idxs": functional_idxs,
                "base_p2_wk": base["p2_wk"],
                "iso_p2_wk": iso["p2_wk"],
                "drop": drop,
                "all_queries_p2_wk": allq["p2_wk"],
                "content_only_p2_wk": content_only["p2_wk"],
                "content_only_delta_vs_iso": content_only["p2_wk"] - iso["p2_wk"],
                "content_only_frac_of_drop": (
                    (content_only["p2_wk"] - iso["p2_wk"]) / drop if drop > 1e-6 else None
                ),
                "functional_all_p2_wk": func_all["p2_wk"],
                "functional_all_delta_vs_iso": func_all["p2_wk"] - iso["p2_wk"],
                "functional_all_frac_of_drop": (
                    (func_all["p2_wk"] - iso["p2_wk"]) / drop if drop > 1e-6 else None
                ),
                "from_isolate": from_iso,
                "on_content": sorted(
                    on_content, key=lambda r: -r["delta_vs_content_only"]
                ),
                "leave_one_out": sorted(loo, key=lambda r: r["delta_vs_all_queries"]),
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{cat}_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    # cross-task table
    print("\n=== CROSS-TASK: content_only frac & top functional-on-content ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"{r['role']}(Δc={r['delta_vs_content_only']:+.2f},"
            f"iso={r['delta_from_isolate_alone']:+.2f},"
            f"ratio={r['gain_ratio_vs_isolate_single']})"
            for r in s["on_content"][:4]
        )
        print(
            f"  {s['object']:16s} content_frac={s['content_only_frac_of_drop']} "
            f"func_all_frac={s['functional_all_frac_of_drop']} | {tops}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
