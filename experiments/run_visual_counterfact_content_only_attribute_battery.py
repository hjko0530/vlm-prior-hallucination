#!/usr/bin/env python3
"""All tasks: only content (non-functional) tokens may read object.

Protocol (no image in prompt):
  - object→out blocked
  - ALL functional roles closed: qmark, im_end_user, im_start, last
  - non-functional tokens may read object (all layers/heads)

Controls: baseline (no patch), iso (nothing reads object).

Reports teacher-forced P(WK) + short free decode on color + attribute battery.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_easy_imstart_head_knockout import score_p_wk_from_lp  # noqa: E402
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
    patch_role_plus_content,
)

_ORIG = qwen_vl.eager_attention_forward

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_content_only_attribute_battery"
)


def content_token_indices(labels: list[str], span: list[int], role_to_qi: dict) -> list[dict]:
    obj_end = max(span)
    func_qi = {role_to_qi[r] for r in CASCADE_ROLES if role_to_qi.get(r) is not None}
    rows = []
    for i, lab in enumerate(labels):
        if i in span:
            continue
        if i in func_qi:
            continue
        side = "left" if i < obj_end else "right"
        rows.append({"qi": i, "token": lab, "side": side})
    return rows


def patch_for_condition(cond, span, role_to_qi):
    if cond == "baseline":
        return nullcontext()
    if cond == "iso":
        return patch_role_plus_content(
            span, role_to_qi, open_role=None, allow_non_functional=False
        )
    if cond == "content_only":
        return patch_role_plus_content(
            span, role_to_qi, open_role=None, allow_non_functional=True
        )
    if cond == "all4_functional":
        # all functional open; content also open (full outside readout except object→out)
        # use open_role trick: we need ALL functional open - patch with all roles active
        # Re-use cascade-style: import patch_cascade_readout
        from run_visual_counterfact_functional_cascade_knockout import patch_cascade_readout

        active = [r for r in CASCADE_ROLES if role_to_qi.get(r) is not None]
        blocked = {r: set() for r in CASCADE_ROLES}
        return patch_cascade_readout(span, role_to_qi, active, blocked)
    raise ValueError(cond)


@torch.no_grad()
def score_prompt(model, processor, prompt, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    return score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)


@torch.no_grad()
def free_decode(model, processor, prompt, ctx, max_new: int = 12) -> str:
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    input_len = inputs["input_ids"].shape[1]
    with ctx:
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--max_new", type=int, default=12)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    conditions = ("baseline", "iso", "content_only", "all4_functional")
    print(f"content-only attribute battery n={len(tasks)}", flush=True)
    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            obj = t["ex"]["object"]
            battery = ATTRIBUTE_BATTERY[obj]
            print(f"\n######## {obj} ########", flush=True)

            # log content tokens from color prompt
            color_prompt = battery[0]["prompt"].format(obj=obj)
            ids = build_chat_inputs(model, processor, color_prompt, None, None)[
                "input_ids"
            ][0].tolist()
            labels = [tok.decode([i]) for i in ids]
            span = find_token_span(tok, ids, obj)
            roles = find_roles(labels, span)
            role_to_qi = {r: roles.get(r) for r in CASCADE_ROLES}
            content = content_token_indices(labels, span, role_to_qi)
            right = [c for c in content if c["side"] == "right"]
            print(
                f"  content tokens (right of object): "
                + ", ".join(f"{c['qi']}:{c['token']!r}" for c in right),
                flush=True,
            )

            task_sum = {
                "object": obj,
                "content_tokens": content,
                "content_right_of_object": right,
                "functional_roles": role_to_qi,
                "attributes": [],
            }

            for attr in battery:
                prompt = attr["prompt"].format(obj=obj)
                ids = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                roles = find_roles(labels, span)
                role_to_qi = {r: roles.get(r) for r in CASCADE_ROLES}

                attr_rec = {"id": attr["id"], "prompt": prompt, "by_condition": {}}
                for cond in conditions:

                    def make_ctx(c=cond):
                        return patch_for_condition(c, span, role_to_qi)

                    score = score_prompt(
                        model,
                        processor,
                        prompt,
                        attr["wk_answers"],
                        attr["cf_answer"],
                        make_ctx(),
                    )
                    free = free_decode(
                        model, processor, prompt, make_ctx(), max_new=args.max_new
                    )
                    rec = {
                        "condition": cond,
                        "p2_wk": score["p2_wk"],
                        "wk_ok": score["wk_ok"],
                        "free": free,
                    }
                    attr_rec["by_condition"][cond] = rec
                    fout.write(
                        json.dumps({"object": obj, "attr": attr["id"], **rec}) + "\n"
                    )

                b = attr_rec["by_condition"]["baseline"]
                i = attr_rec["by_condition"]["iso"]
                c = attr_rec["by_condition"]["content_only"]
                a = attr_rec["by_condition"]["all4_functional"]
                print(
                    f"  [{attr['id']:10s}] base={b['p2_wk']:.3f} iso={i['p2_wk']:.3f} "
                    f"content={c['p2_wk']:.3f} all4={a['p2_wk']:.3f} "
                    f"content_free={c['free']!r}",
                    flush=True,
                )
                task_sum["attributes"].append(attr_rec)

            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    lines = [
        "# Content-only readout (all functional tokens closed)",
        "",
        "Only non-functional prompt tokens may read object; functional roles blocked.",
        "",
        "| task | attr | baseline | iso | **content_only** | all4_func | content free |",
        "|------|------|----------|-----|------------------|-----------|--------------|",
    ]
    for ts in all_summaries:
        for a in ts["attributes"]:
            b = a["by_condition"]["baseline"]
            iso = a["by_condition"]["iso"]
            c = a["by_condition"]["content_only"]
            af = a["by_condition"]["all4_functional"]
            lines.append(
                f"| {ts['object']} | {a['id']} | {b['p2_wk']:.3f} | {iso['p2_wk']:.3f} | "
                f"**{c['p2_wk']:.3f}** | {af['p2_wk']:.3f} | {c['free'][:20]} |"
            )

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
