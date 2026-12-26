#!/usr/bin/env python3
"""Content + one functional open, block no_img greedy set on that functional.

Base (per role R in last/im_start/qmark/im_end_user):
  allowed queries = all content tokens + ONLY role R's query
  (other functional tokens blocked from object)

Then block the no_img KO greedy (L,h) set on R's query only.

Compare vs content_only, all_open, isolate on:
  no_img | CF_clear | CF_noise320
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_visual_counterfact_all_open_block_greedy_heads import (  # noqa: E402
    ROLE_SUMMARY,
    load_greedy_sets,
    patch_all_open_per_query_head_blocks,
    score_p_wk_from_lp,
)
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    resize_pair,
    stable_seed,
)
from run_visual_counterfact_prior_leak_token_addback import (  # noqa: E402
    find_token_span,
    make_prompt,
    patch_token_reads_object,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_content_plus_func_block_greedy"
)

ROLE_KEY = {
    "last": "last",
    "im_start": "im_start",
    "qmark": "qmark",
    "im_end_user": "im_end_user",
}
_ORIG = qwen_vl.eager_attention_forward


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


@contextmanager
def patch_allowed_queries_head_blocks(
    object_positions: list[int],
    allowed_queries: set[int],
    query_head_blocks: dict[int, set[tuple[int, int]]] | None = None,
    *,
    block_object_reads_out: bool = True,
):
    """Only allowed_queries may read object; optional per-query head blocks."""
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    allow = set(allowed_queries)
    blocks = query_head_blocks or {}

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

        if block_object_reads_out and obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        if obj_k.numel():
            obj_set = set(obj_q.tolist())
            for qi in range(q_len):
                if qi in obj_set:
                    continue
                if qi not in allow:
                    attn_weights[:, :, qi, obj_k] = neg
                    continue
                blocked_h = {h for (ell, h) in blocks.get(qi, set()) if ell == L}
                for h in blocked_h:
                    if 0 <= h < nH:
                        attn_weights[:, h, qi, obj_k] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


@torch.no_grad()
def run_score(model, processor, prompt, image, span, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out, inputs
    return sc


def content_and_func_queries(roles: dict, span: list[int], n_tokens: int) -> tuple[set[int], set[int]]:
    obj_set = set(span)
    func_qi = {roles[r] for r in CASCADE_ROLES if roles.get(r) is not None}
    content_qi = {i for i in range(n_tokens) if i not in obj_set and i not in func_qi}
    return content_qi, func_qi


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    greedy_by_role = load_greedy_sets()
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = []
    for t in json.loads(args.tasks_json.read_text()):
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    settings = ["no_img", "cf_clear", f"cf_noise{int(args.noise_sigma)}"]
    roles_to_test = list(CASCADE_ROLES)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": "content + one functional; block no_img greedy on that functional",
                "roles": roles_to_test,
                "settings": settings,
                "noise_sigma": args.noise_sigma,
            },
            indent=2,
        )
    )

    print(f"content+func block-greedy  n={len(tasks)}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            prompt = make_prompt(obj)
            role_greedy = {r: greedy_by_role[r].get(obj, []) for r in ROLE_SUMMARY}

            wk0 = decode_image(ex["original_image"])
            cf0 = decode_image(ex["counterfact_image"])
            wk0, cf0 = resize_pair(wk0, cf0, args.max_side)
            seed = stable_seed(ex["row_idx"], "content_func_greedy", args.noise_sigma)
            images = {
                "no_img": None,
                "cf_clear": cf0.copy(),
                f"cf_noise{int(args.noise_sigma)}": add_pixel_gauss(
                    cf0, args.noise_sigma, seed
                ),
            }

            print(f"\n######## {obj} ########", flush=True)
            by_setting = {}

            for setting, image in images.items():
                inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
                ids = inputs["input_ids"][0].tolist()
                del inputs
                labels = [processor.tokenizer.decode([i]) for i in ids]
                span = find_token_span(processor.tokenizer, ids, obj)
                roles = find_roles(labels, span)
                content_qi, func_qi = content_and_func_queries(roles, span, len(ids))
                non_obj = [i for i in range(len(ids)) if i not in set(span)]

                ref = {}
                ref["baseline"] = run_score(
                    model, processor, prompt, image, span,
                    ex["wk_answers"], ex["cf_answer"], nullcontext(),
                )["p2_wk"]
                ref["isolate"] = run_score(
                    model, processor, prompt, image, span,
                    ex["wk_answers"], ex["cf_answer"],
                    patch_token_reads_object(span, set()),
                )["p2_wk"]
                ref["all_open"] = run_score(
                    model, processor, prompt, image, span,
                    ex["wk_answers"], ex["cf_answer"],
                    patch_token_reads_object(span, set(non_obj)),
                )["p2_wk"]
                ref["content_only"] = run_score(
                    model, processor, prompt, image, span,
                    ex["wk_answers"], ex["cf_answer"],
                    patch_allowed_queries_head_blocks(span, content_qi),
                )["p2_wk"]

                per_role = {}
                for role in roles_to_test:
                    qi = roles.get(role)
                    if qi is None:
                        continue
                    allowed = set(content_qi) | {qi}
                    greedy = [(L, h) for L, h in role_greedy.get(role, [])]
                    p_open = run_score(
                        model, processor, prompt, image, span,
                        ex["wk_answers"], ex["cf_answer"],
                        patch_allowed_queries_head_blocks(span, allowed),
                    )["p2_wk"]
                    p_block = run_score(
                        model, processor, prompt, image, span,
                        ex["wk_answers"], ex["cf_answer"],
                        patch_allowed_queries_head_blocks(
                            span, allowed, {qi: set(greedy)},
                        ),
                    )["p2_wk"]
                    hide = p_open - p_block
                    per_role[role] = {
                        "query_idx": qi,
                        "n_content": len(content_qi),
                        "greedy_n": len(greedy),
                        "content_plus_role": p_open,
                        "content_plus_role_block_greedy": p_block,
                        "hide_delta": hide,
                    }
                    fout.write(
                        json.dumps(
                            {
                                "object": obj,
                                "setting": setting,
                                "role": role,
                                "content_only": ref["content_only"],
                                "content_plus_role": p_open,
                                "block_greedy": p_block,
                                "hide_delta": hide,
                                "greedy_n": len(greedy),
                            }
                        )
                        + "\n"
                    )

                by_setting[setting] = {"ref": ref, "per_role": per_role}
                print(
                    f"  [{setting}] base={ref['baseline']:.3f} "
                    f"content={ref['content_only']:.3f} all={ref['all_open']:.3f}",
                    flush=True,
                )
                for role, pr in per_role.items():
                    print(
                        f"    +{role:12s} open={pr['content_plus_role']:.3f} "
                        f"−greedy={pr['content_plus_role_block_greedy']:.3f} "
                        f"Δ={pr['hide_delta']:+.3f}",
                        flush=True,
                    )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "greedy_sets": {
                    r: [[L, h] for L, h in gs] for r, gs in role_greedy.items()
                },
                "by_setting": by_setting,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    # markdown: cf_noise hide by role
    noise_key = f"cf_noise{int(args.noise_sigma)}"
    lines = [
        "# Content + one functional; block no_img greedy",
        "",
        f"On **{noise_key}**: content tokens + one functional open; "
        "block that role's no_img KO greedy set.",
        "",
        "| Task | role | content | +role | −greedy | hide Δ |",
        "|------|------|---------|-------|---------|--------|",
    ]
    for s in all_summaries:
        ref = s["by_setting"][noise_key]["ref"]
        for role, pr in s["by_setting"][noise_key]["per_role"].items():
            lines.append(
                f"| {s['object']} | {role} | {ref['content_only']:.3f} | "
                f"{pr['content_plus_role']:.3f} | "
                f"{pr['content_plus_role_block_greedy']:.3f} | "
                f"{pr['hide_delta']:+.3f} |"
            )
    lines += ["", "## no_img reference", ""]
    lines += [
        "| Task | role | content | +role | −greedy | hide Δ |",
        "|------|------|---------|-------|---------|--------|",
    ]
    for s in all_summaries:
        ref = s["by_setting"]["no_img"]["ref"]
        for role, pr in s["by_setting"]["no_img"]["per_role"].items():
            lines.append(
                f"| {s['object']} | {role} | {ref['content_only']:.3f} | "
                f"{pr['content_plus_role']:.3f} | "
                f"{pr['content_plus_role_block_greedy']:.3f} | "
                f"{pr['hide_delta']:+.3f} |"
            )

    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
