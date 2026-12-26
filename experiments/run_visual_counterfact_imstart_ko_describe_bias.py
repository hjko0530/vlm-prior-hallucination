#!/usr/bin/env python3
"""Describe-object free decode under im_start-only ± narrow greedy KO.

Question
  On easy oro tasks, only assistant <|im_start|> may read object (narrow base).
  Knock out the greedy head set found under that base (color P(WK) shrinks).
  Ask the model to *describe* the object (no color question): do non-color
  object priors (breed, shape, category, …) still show up in free text?

Conditions (no_img, named object in prompt)
  baseline     — no attention patch
  iso          — object↔outside blocked both ways (no query reads object)
  imstart_open — only im_start reads object (all layers/heads)
  imstart_ko   — same + block greedy heads from narrow im_start KO summary

Prompts
  color    — original VC color prompt (sanity: P2_WK + short free decode)
  describe — open-ended one-sentence description (main test)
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

from run_visual_counterfact_easy_imstart_head_knockout import (  # noqa: E402
    patch_query_reads_object,
    score_p_wk_from_lp,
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
    make_prompt as make_color_prompt,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_imstart_ko_describe_bias"
)

IMSTART_SUMMARY_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_imstart_head_knockout"
    / "summary.json"
)

COLORS = {
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "grey",
    "gold",
    "silver",
    "tan",
    "beige",
    "maroon",
    "navy",
    "olive",
    "crimson",
    "scarlet",
}


def make_describe_prompt(obj: str) -> str:
    return (
        f"Look at the image carefully. Describe this {obj} in one short sentence."
    )


def greedy_blocked_from_summary(task: dict) -> list[tuple[int, int]]:
    g = task.get("greedy") or []
    if not g:
        return []
    last = g[-1]
    blocked = last.get("blocked")
    if blocked:
        return [(int(a), int(b)) for a, b in blocked]
    if last.get("added"):
        return [(int(last["added"][0]), int(last["added"][1]))]
    return []


def find_assistant_im_start(labels: list[str]) -> int:
    """Last <|im_start|> that precedes 'assistant' (chat assistant turn)."""
    for i in range(len(labels) - 1):
        if labels[i] == "<|im_start|>" and labels[i + 1].strip().lower() == "assistant":
            return i
    # fallback: last im_start
    for i in range(len(labels) - 1, -1, -1):
        if labels[i] == "<|im_start|>":
            return i
    raise RuntimeError("assistant <|im_start|> not found")


def color_words_in(text: str) -> list[str]:
    low = re.sub(r"[^a-z\s\-]", " ", (text or "").lower())
    return [w for w in low.split() if w in COLORS]


@torch.no_grad()
def free_decode(model, processor, prompt, *, max_new: int, ctx) -> str:
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    input_len = inputs["input_ids"].shape[1]
    with ctx:
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def patch_for_condition(cond: str, span, im_start_qi, blocked: set[tuple[int, int]]):
    if cond == "baseline":
        return nullcontext()
    if cond == "iso":
        return patch_query_reads_object(
            span, [], blocked_heads=None, block_object_reads_out=True
        )
    if cond == "imstart_open":
        return patch_query_reads_object(
            span, [im_start_qi], blocked_heads=None, block_object_reads_out=True
        )
    if cond == "imstart_ko":
        return patch_query_reads_object(
            span,
            [im_start_qi],
            blocked_heads=set(blocked),
            block_object_reads_out=True,
        )
    raise ValueError(cond)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--from_imstart_summary", type=Path, default=IMSTART_SUMMARY_DEFAULT)
    p.add_argument("--max_new_color", type=int, default=8)
    p.add_argument("--max_new_describe", type=int, default=48)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    im_by_obj = {t["object"]: t for t in json.loads(args.from_imstart_summary.read_text())}

    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        info = im_by_obj[t["object"]]
        blocked = greedy_blocked_from_summary(info)
        tasks.append(
            {
                **t,
                "ex": ex,
                "greedy_blocked": blocked,
                "imstart_base_ref": info.get("imstart_base_p2_wk"),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    conditions = ("baseline", "iso", "imstart_open", "imstart_ko")
    print(
        f"imstart_ko_describe n={len(tasks)} conditions={conditions}",
        flush=True,
    )
    t0 = time.time()
    all_rows = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            blocked = {(int(a), int(b)) for a, b in t["greedy_blocked"]}
            print(f"\n######## {obj} ########", flush=True)
            print(f"  greedy_blocked={sorted(blocked)}", flush=True)

            task_row = {
                "object": obj,
                "row_idx": ex["row_idx"],
                "wk_answers": ex["wk_answers"],
                "cf_answer": ex["cf_answer"],
                "greedy_blocked": [list(h) for h in sorted(blocked)],
                "imstart_base_ref": t["imstart_base_ref"],
                "by_condition": {},
            }

            for cond in conditions:
                print(f"  --- {cond} ---", flush=True)

                # Color prompt: P2_WK + free decode
                color_prompt = make_color_prompt(obj)
                ids = build_chat_inputs(model, processor, color_prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                if not span:
                    raise RuntimeError(f"object span missing for color prompt: {obj}")
                im_qi = find_assistant_im_start(labels)
                inputs = build_chat_inputs(
                    model, processor, color_prompt, None, answer=None
                )
                with patch_for_condition(cond, span, im_qi, blocked):
                    out = model(**inputs, use_cache=False)
                lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
                score = score_p_wk_from_lp(
                    lp, tok, ex["wk_answers"], ex["cf_answer"]
                )
                del out

                color_text = free_decode(
                    model,
                    processor,
                    color_prompt,
                    max_new=args.max_new_color,
                    ctx=patch_for_condition(cond, span, im_qi, blocked),
                )

                # Describe prompt
                desc_prompt = make_describe_prompt(obj)
                ids_d = build_chat_inputs(model, processor, desc_prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels_d = [tok.decode([i]) for i in ids_d]
                span_d = find_token_span(tok, ids_d, obj)
                if not span_d:
                    raise RuntimeError(f"object span missing for describe prompt: {obj}")
                im_qi_d = find_assistant_im_start(labels_d)
                desc_text = free_decode(
                    model,
                    processor,
                    desc_prompt,
                    max_new=args.max_new_describe,
                    ctx=patch_for_condition(cond, span_d, im_qi_d, blocked),
                )

                rec = {
                    "condition": cond,
                    "color_p2_wk": score["p2_wk"],
                    "color_wk_ok": score["wk_ok"],
                    "color_free": color_text,
                    "color_words_in_free": color_words_in(color_text),
                    "describe_free": desc_text,
                    "color_words_in_describe": color_words_in(desc_text),
                    "im_start_qi_color": im_qi,
                    "im_start_qi_describe": im_qi_d,
                    "span_color": span,
                    "span_describe": span_d,
                }
                task_row["by_condition"][cond] = rec
                print(
                    f"    color P(WK)={score['p2_wk']:.3f} free={color_text!r}",
                    flush=True,
                )
                print(f"    describe: {desc_text!r}", flush=True)
                fout.write(json.dumps({"object": obj, **rec}) + "\n")
                fout.flush()

            all_rows.append(task_row)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_row, indent=2)
            )

    # Compact human table
    lines = [
        "# im_start-only ± narrow greedy KO — describe bias",
        "",
        "Greedy sets from `visual_counterfact_easy_imstart_head_knockout`.",
        "",
    ]
    for row in all_rows:
        lines.append(f"## {row['object']}")
        lines.append(f"greedy: {row['greedy_blocked']}")
        lines.append("")
        lines.append("| condition | P(WK) color | color free | describe |")
        lines.append("|-----------|-------------|------------|----------|")
        for cond in conditions:
            c = row["by_condition"][cond]
            cf = c["color_free"].replace("|", "/").replace("\n", " ")
            df = c["describe_free"].replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {cond} | {c['color_p2_wk']:.3f} | {cf} | {df} |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_rows, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
