#!/usr/bin/env python3
"""Group add-back on attribute battery: functional vs content.

From isolation, open one group of query tokens (all layers/heads):
  iso              — nothing reads object
  all_open         — all non-object queries
  functional_only  — CASCADE roles: qmark, im_end_user, im_start, last
  content_only     — all non-object queries except those 4 roles
  + each CASCADE role alone (single functional add-back)

Ask: for non-color attributes, is the world prior also carried by functional tokens?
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
)
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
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
    / "visual_counterfact_attr_group_addback"
)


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
            battery = ATTRIBUTE_BATTERY.get(obj)
            if not battery:
                print(f"SKIP no battery for {obj!r}", flush=True)
                continue

            print(f"\n######## {obj} ########", flush=True)
            task_sum = {"object": obj, "attributes": []}

            for spec in battery:
                prompt = spec["prompt"].format(obj=obj)
                ids = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                if not span:
                    raise RuntimeError(f"no span for {obj} attr={spec['id']}")
                roles = find_roles(labels, span)
                obj_set = set(span)
                all_q = {i for i in range(len(ids)) if i not in obj_set}
                func_q = {
                    roles[r]
                    for r in CASCADE_ROLES
                    if roles.get(r) is not None
                }
                content_q = all_q - func_q

                groups = {
                    "iso": set(),
                    "all_open": all_q,
                    "functional_only": func_q,
                    "content_only": content_q,
                }
                for r in CASCADE_ROLES:
                    if roles.get(r) is not None:
                        groups[f"role_{r}"] = {roles[r]}

                scored = {}
                for name, allowed in groups.items():
                    sc = score_with_allowed(
                        model,
                        processor,
                        prompt,
                        spec["wk_answers"],
                        spec["cf_answer"],
                        span,
                        allowed,
                    )
                    scored[name] = {
                        "p2_wk": sc["p2_wk"],
                        "wk_ok": sc["wk_ok"],
                        "n_open": len(allowed),
                    }
                    fout.write(
                        json.dumps(
                            {
                                "object": obj,
                                "attr": spec["id"],
                                "group": name,
                                **scored[name],
                            }
                        )
                        + "\n"
                    )

                iso_p = scored["iso"]["p2_wk"]
                all_p = scored["all_open"]["p2_wk"]
                room = all_p - iso_p
                func_p = scored["functional_only"]["p2_wk"]
                cont_p = scored["content_only"]["p2_wk"]
                func_frac = (func_p - iso_p) / room if abs(room) > 1e-6 else None
                cont_frac = (cont_p - iso_p) / room if abs(room) > 1e-6 else None

                print(
                    f"  [{spec['id']:10s}] iso={iso_p:.3f} all={all_p:.3f} "
                    f"func={func_p:.3f} (frac={func_frac or 0:.2f}) "
                    f"content={cont_p:.3f} (frac={cont_frac or 0:.2f})",
                    flush=True,
                )
                for r in CASCADE_ROLES:
                    key = f"role_{r}"
                    if key in scored:
                        rp = scored[key]["p2_wk"]
                        rfrac = (rp - iso_p) / room if abs(room) > 1e-6 else None
                        print(
                            f"           {r:12s} P={rp:.3f} frac={rfrac or 0:.2f} "
                            f"tok={labels[roles[r]]!r}",
                            flush=True,
                        )

                rec = {
                    "id": spec["id"],
                    "prompt": prompt,
                    "roles": {k: roles.get(k) for k in CASCADE_ROLES},
                    "n_functional": len(func_q),
                    "n_content": len(content_q),
                    "iso_p2_wk": iso_p,
                    "all_open_p2_wk": all_p,
                    "room": room,
                    "functional_only_p2_wk": func_p,
                    "content_only_p2_wk": cont_p,
                    "functional_frac_room": func_frac,
                    "content_frac_room": cont_frac,
                    "winner": (
                        "functional"
                        if func_p > cont_p + 0.05
                        else "content"
                        if cont_p > func_p + 0.05
                        else "tie"
                    ),
                    "by_group": scored,
                }
                task_sum["attributes"].append(rec)

            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    lines = [
        "# Attribute group add-back: functional vs content",
        "",
        "From iso, open one group. Functional = `?`, `<|im_end|>`, `<|im_start|>`, last `\\n`.",
        "",
    ]
    for ts in all_tasks:
        lines.append(f"## {ts['object']}")
        lines.append("")
        lines.append(
            "| attr | iso | all_open | **func_only** | func frac | **content_only** | content frac | winner |"
        )
        lines.append(
            "|------|-----|----------|---------------|-----------|------------------|--------------|--------|"
        )
        for a in ts["attributes"]:
            ff = f"{a['functional_frac_room']:.2f}" if a["functional_frac_room"] is not None else "—"
            cf = f"{a['content_frac_room']:.2f}" if a["content_frac_room"] is not None else "—"
            lines.append(
                f"| {a['id']} | {a['iso_p2_wk']:.3f} | {a['all_open_p2_wk']:.3f} | "
                f"**{a['functional_only_p2_wk']:.3f}** | {ff} | "
                f"**{a['content_only_p2_wk']:.3f}** | {cf} | {a['winner']} |"
            )
        lines.append("")
        lines.append("| attr | qmark | im_end | im_start | last |")
        lines.append("|------|-------|--------|----------|------|")
        for a in ts["attributes"]:
            def g(name):
                row = a["by_group"].get(name)
                return f"{row['p2_wk']:.3f}" if row else "—"

            lines.append(
                f"| {a['id']} | {g('role_qmark')} | {g('role_im_end_user')} | "
                f"{g('role_im_start')} | {g('role_last')} |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
