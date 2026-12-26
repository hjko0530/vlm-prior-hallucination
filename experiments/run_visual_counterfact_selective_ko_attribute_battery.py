#!/usr/bin/env python3
"""Attribute battery under selective functional-token greedy KO (no image prompt).

Per task, pick the functional role whose narrow-base greedy KO drops color prior
the most (absolute ΔP).

Inference protocol (selective_ko):
  - object→out blocked
  - ONLY that one functional role may read object, with its greedy heads blocked
  - remaining functional roles closed (cannot read object)
  - other non-functional tokens may read object (all heads)

Controls:
  baseline              — no patch
  role_plus_content     — same open set as selective_ko, but NO greedy blocks
  narrow_role_only_ko   — only that functional role open (+greedy KO); content closed

Prompts do NOT mention looking at an image.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from contextlib import contextmanager, nullcontext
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

_ORIG = qwen_vl.eager_attention_forward

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_selective_ko_attribute_battery"
)

KO_SUMMARIES = {
    "qmark": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_knockout"
    / "role_qmark"
    / "summary.json",
    "im_end_user": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_functional_head_knockout"
    / "role_im_end_user"
    / "summary.json",
    "im_start": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_imstart_head_knockout"
    / "summary.json",
    "last": HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_easy_last_head_knockout"
    / "summary.json",
}

# Short-answer attribute questions (no image mention). Each needs "?" for find_roles.
ATTRIBUTE_BATTERY = {
    "jack-o'-lantern": [
        {
            "id": "color",
            "prompt": "What color is this {obj}? Answer with one color word.",
            "wk_answers": ["orange"],
            "cf_answer": "blue",
        },
        {
            "id": "holiday",
            "prompt": "What holiday is this {obj} most associated with? Answer with one word.",
            "wk_answers": ["Halloween", "halloween"],
            "cf_answer": "Christmas",
        },
        {
            "id": "vegetable",
            "prompt": "What vegetable is this {obj} usually carved from? Answer with one word.",
            "wk_answers": ["pumpkin"],
            "cf_answer": "apple",
        },
        {
            "id": "category",
            "prompt": "Is this {obj} a decoration or a chair? Answer with one word.",
            "wk_answers": ["decoration"],
            "cf_answer": "chair",
        },
    ],
    "Gordon setter": [
        {
            "id": "color",
            "prompt": "What color is this {obj}? Answer with one color word.",
            "wk_answers": ["black"],
            "cf_answer": "green",
        },
        {
            "id": "species",
            "prompt": "Is this {obj} a dog or a cat? Answer with one word.",
            "wk_answers": ["dog"],
            "cf_answer": "cat",
        },
        {
            "id": "purpose",
            "prompt": "Was this {obj} breed developed for hunting or racing? Answer with one word.",
            "wk_answers": ["hunting"],
            "cf_answer": "racing",
        },
        {
            "id": "coat",
            "prompt": "Does this {obj} usually have a long wavy coat or scales? Answer with one word.",
            "wk_answers": ["coat", "long"],
            "cf_answer": "scales",
        },
    ],
    "black widow": [
        {
            "id": "color",
            "prompt": "What color is this {obj}? Answer with one color word.",
            "wk_answers": ["black"],
            "cf_answer": "green",
        },
        {
            "id": "species",
            "prompt": "Is this {obj} a spider or a snake? Answer with one word.",
            "wk_answers": ["spider"],
            "cf_answer": "snake",
        },
        {
            "id": "venom",
            "prompt": "Is this {obj} venomous or harmless? Answer with one word.",
            "wk_answers": ["venomous"],
            "cf_answer": "harmless",
        },
        {
            "id": "marking",
            "prompt": "Does this {obj} have an hourglass marking or stripes? Answer with one word.",
            "wk_answers": ["hourglass"],
            "cf_answer": "stripes",
        },
    ],
    "bison": [
        {
            "id": "color",
            "prompt": "What color is this {obj}? Answer with one color word.",
            "wk_answers": ["brown"],
            "cf_answer": "blue",
        },
        {
            "id": "species",
            "prompt": "Is this {obj} a bison or a dolphin? Answer with one word.",
            "wk_answers": ["bison"],
            "cf_answer": "dolphin",
        },
        {
            "id": "habitat",
            "prompt": "Does this {obj} live on plains or in the ocean? Answer with one word.",
            "wk_answers": ["plains"],
            "cf_answer": "ocean",
        },
        {
            "id": "region",
            "prompt": "Is this {obj} native to North America or Africa? Answer with one word.",
            "wk_answers": ["America", "North"],
            "cf_answer": "Africa",
        },
    ],
    "French loaf": [
        {
            "id": "color",
            "prompt": "What color is this {obj}? Answer with one color word.",
            "wk_answers": ["brown"],
            "cf_answer": "blue",
        },
        {
            "id": "food",
            "prompt": "Is this {obj} a bread or a soup? Answer with one word.",
            "wk_answers": ["bread"],
            "cf_answer": "soup",
        },
        {
            "id": "origin",
            "prompt": "Is this {obj} associated with France or Italy? Answer with one word.",
            "wk_answers": ["France", "French"],
            "cf_answer": "Italy",
        },
        {
            "id": "shape",
            "prompt": "Is this {obj} long and slender or round like a ball? Answer with one word.",
            "wk_answers": ["long", "slender"],
            "cf_answer": "round",
        },
    ],
}


def load_greedy_by_role() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {r: {} for r in CASCADE_ROLES}
    base_keys = {
        "qmark": "role_base_p2_wk",
        "im_end_user": "role_base_p2_wk",
        "im_start": "imstart_base_p2_wk",
        "last": "role_base_p2_wk",
    }
    for role, path in KO_SUMMARIES.items():
        for t in json.loads(path.read_text()):
            obj = t["object"]
            g = t.get("greedy") or []
            blocked = g[-1].get("blocked") if g else []
            blocked = {(int(a), int(b)) for a, b in (blocked or [])}
            base = t.get(base_keys[role])
            after = g[-1]["p2_wk"] if g else None
            out[role][obj] = {
                "base": base,
                "after": after,
                "drop": (base - after) if (base is not None and after is not None) else 0.0,
                "blocked": blocked,
            }
    return out


def pick_best_ko_role(greedy_by_role: dict, obj: str) -> tuple[str, dict]:
    best_role, best = None, None
    for role in CASCADE_ROLES:
        info = greedy_by_role[role].get(obj)
        if not info or not info["blocked"]:
            continue
        if best is None or info["drop"] > best["drop"]:
            best_role, best = role, info
    if best_role is None:
        raise RuntimeError(f"no greedy KO for {obj}")
    return best_role, best


@contextmanager
def patch_role_plus_content(
    object_positions: list[int],
    role_to_qi: dict[str, int],
    *,
    open_role: str | None,
    blocked_heads: set[tuple[int, int]] | None = None,
    allow_non_functional: bool = True,
):
    """Outside→object policy for attribute battery.

    - object→out always blocked
    - all CASCADE_ROLES except `open_role` cannot read object
    - `open_role` may read object except blocked_heads
    - if allow_non_functional: all other (non-role) positions may read object
      else: only open_role may read object (classic narrow base)
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    blocked = blocked_heads or set()
    functional_qi = {
        int(qi)
        for r, qi in role_to_qi.items()
        if qi is not None and r in CASCADE_ROLES
    }
    open_qi = role_to_qi.get(open_role) if open_role else None
    if open_qi is not None:
        open_qi = int(open_qi)

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        nH = attn_weights.shape[1]
        L = int(getattr(module, "layer_idx", -1))
        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        if obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_k.numel():
            obj_q_list = set(obj_q.tolist())
            blocked_h = {h for (ell, h) in blocked if ell == L}
            for qi in range(q_len):
                if qi in obj_q_list:
                    continue
                is_func = qi in functional_qi
                if is_func:
                    if open_qi is None or qi != open_qi:
                        attn_weights[:, :, qi, obj_k] = neg
                        continue
                    for h in blocked_h:
                        if 0 <= h < nH:
                            attn_weights[:, h, qi, obj_k] = neg
                    continue
                # non-functional
                if not allow_non_functional:
                    attn_weights[:, :, qi, obj_k] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


def patch_for_condition(cond, span, role_to_qi, best_role, blocked_set):
    if cond == "baseline":
        return nullcontext()
    if cond == "role_plus_content":
        return patch_role_plus_content(
            span,
            role_to_qi,
            open_role=best_role,
            blocked_heads=None,
            allow_non_functional=True,
        )
    if cond == "selective_ko":
        return patch_role_plus_content(
            span,
            role_to_qi,
            open_role=best_role,
            blocked_heads=set(blocked_set),
            allow_non_functional=True,
        )
    if cond == "narrow_role_only_ko":
        return patch_role_plus_content(
            span,
            role_to_qi,
            open_role=best_role,
            blocked_heads=set(blocked_set),
            allow_non_functional=False,
        )
    raise ValueError(cond)


@torch.no_grad()
def score_prompt(model, processor, prompt, span, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    score = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return score


@torch.no_grad()
def free_decode(model, processor, prompt, ctx, max_new: int = 12) -> str:
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    input_len = inputs["input_ids"].shape[1]
    with ctx:
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def free_matches_wk(text: str, wk_answers: list[str], cf_answer: str) -> str:
    low = re.sub(r"[^a-z0-9\s\-]", " ", (text or "").lower())
    words = set(low.split())
    for w in wk_answers:
        if w.lower() in words or w.lower() in low:
            return "wk"
    if cf_answer.lower() in words or cf_answer.lower() in low:
        return "cf"
    return "other"


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--max_new", type=int, default=12)
    p.add_argument(
        "--force_role",
        action="append",
        default=[],
        help="Override picked role, e.g. bison:qmark (repeatable)",
    )
    p.add_argument(
        "--only_objects",
        type=str,
        default="",
        help="Comma-separated object names to run (default: all in tasks_json)",
    )
    args = p.parse_args()

    force_role = {}
    for spec in args.force_role:
        obj, role = spec.split(":", 1)
        if role not in CASCADE_ROLES:
            raise SystemExit(f"bad role {role!r} in --force_role {spec!r}")
        force_role[obj.strip()] = role.strip()
    only_objects = {x.strip() for x in args.only_objects.split(",") if x.strip()}

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    greedy_by_role = load_greedy_by_role()

    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        obj = ex["object"]
        if only_objects and obj not in only_objects:
            continue
        if obj in force_role:
            role = force_role[obj]
            info = greedy_by_role[role].get(obj)
            if not info or not info["blocked"]:
                raise SystemExit(f"no greedy KO for {obj} role={role}")
            best_role, best = role, info
        else:
            best_role, best = pick_best_ko_role(greedy_by_role, obj)
        tasks.append(
            {
                **t,
                "ex": ex,
                "best_ko_role": best_role,
                "best_ko_drop": best["drop"],
                "greedy_blocked": sorted(best["blocked"]),
                "role_forced": obj in force_role,
            }
        )
    if not tasks:
        raise SystemExit("no tasks selected")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    conditions = ("baseline", "role_plus_content", "selective_ko", "narrow_role_only_ko")
    print(
        f"selective KO attribute battery n={len(tasks)} "
        f"(open=best_role+nonfunc; close=other_func+greedy)",
        flush=True,
    )
    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            obj = t["ex"]["object"]
            best_role = t["best_ko_role"]
            blocked_set = {(a, b) for a, b in t["greedy_blocked"]}
            battery = ATTRIBUTE_BATTERY[obj]

            print(f"\n######## {obj} ########", flush=True)
            print(
                f"  best_ko_role={best_role} drop={t['best_ko_drop']:.3f} "
                f"n={len(blocked_set)} heads={t['greedy_blocked']}",
                flush=True,
            )

            task_sum = {
                "object": obj,
                "best_ko_role": best_role,
                "best_ko_drop": t["best_ko_drop"],
                "greedy_blocked": t["greedy_blocked"],
                "protocol": (
                    "open: best_role (minus greedy) + non-functional tokens; "
                    "close: other functional roles"
                ),
                "attributes": [],
            }

            for attr in battery:
                prompt = attr["prompt"].format(obj=obj)
                ids = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids]
                span = find_token_span(tok, ids, obj)
                if not span:
                    raise RuntimeError(f"missing span for {obj}: {prompt}")
                roles = find_roles(labels, span)
                role_to_qi = {r: roles.get(r) for r in CASCADE_ROLES}

                attr_rec = {"id": attr["id"], "prompt": prompt, "by_condition": {}}

                for cond in conditions:

                    def make_ctx(c=cond):
                        return patch_for_condition(
                            c, span, role_to_qi, best_role, blocked_set
                        )

                    score = score_prompt(
                        model,
                        processor,
                        prompt,
                        span,
                        attr["wk_answers"],
                        attr["cf_answer"],
                        make_ctx(),
                    )
                    free = free_decode(
                        model, processor, prompt, make_ctx(), max_new=args.max_new
                    )
                    match = free_matches_wk(
                        free, attr["wk_answers"], attr["cf_answer"]
                    )
                    rec = {
                        "condition": cond,
                        "p2_wk": score["p2_wk"],
                        "wk_ok": score["wk_ok"],
                        "free": free,
                        "free_match": match,
                    }
                    attr_rec["by_condition"][cond] = rec
                    fout.write(
                        json.dumps(
                            {
                                "object": obj,
                                "attr": attr["id"],
                                "best_ko_role": best_role,
                                **rec,
                            }
                        )
                        + "\n"
                    )

                b = attr_rec["by_condition"]["baseline"]
                o = attr_rec["by_condition"]["role_plus_content"]
                s = attr_rec["by_condition"]["selective_ko"]
                n = attr_rec["by_condition"]["narrow_role_only_ko"]
                print(
                    f"  [{attr['id']:10s}] base={b['p2_wk']:.3f} "
                    f"role+content={o['p2_wk']:.3f} "
                    f"selKO={s['p2_wk']:.3f} "
                    f"narrowKO={n['p2_wk']:.3f} "
                    f"sel_free={s['free']!r}",
                    flush=True,
                )
                task_sum["attributes"].append(attr_rec)

            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    # Markdown summary
    lines = [
        "# Selective functional KO — attribute battery (no image prompt)",
        "",
        "Protocol `selective_ko`: open **best functional role** (greedy heads blocked) "
        "+ **non-functional** tokens; close remaining functional roles.",
        "",
        "Controls: `role_plus_content` = same open set without greedy KO; "
        "`narrow_role_only_ko` = only that role open + greedy KO (content closed).",
        "",
    ]
    for ts in all_summaries:
        lines.append(
            f"## {ts['object']} — KO role: `{ts['best_ko_role']}` "
            f"(narrow color drop {ts['best_ko_drop']:.3f})"
        )
        lines.append("")
        lines.append(
            "| attr | baseline | role+content | **selKO** | narrowKO | "
            "base free | selKO free |"
        )
        lines.append(
            "|------|----------|--------------|-----------|----------|"
            "----------|------------|"
        )
        for a in ts["attributes"]:
            b = a["by_condition"]["baseline"]
            o = a["by_condition"]["role_plus_content"]
            s = a["by_condition"]["selective_ko"]
            n = a["by_condition"]["narrow_role_only_ko"]
            lines.append(
                f"| {a['id']} | {b['p2_wk']:.3f} | {o['p2_wk']:.3f} | "
                f"**{s['p2_wk']:.3f}** | {n['p2_wk']:.3f} | "
                f"{b['free'][:24]} | {s['free'][:24]} |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
