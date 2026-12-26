#!/usr/bin/env python3
"""Transfer no_img functional-head KO greedy sets onto CF images (+ noise).

Loads per-task greedy (L,h) sets discovered under no_img (role-narrow KO),
then applies the SAME all-open + block-greedy intervention on:
  no_img | CF_clear (σ=0) | CF_noise320 (σ=320)

Heads transfer; query/object positions are re-resolved per image tokenization.

Configs per setting
  baseline | isolate | all_open | block_greedy_{last,im_start,im_end,qmark}
  | block_greedy_all_roles

Metric: first-token P2(WK). On CF images, high P(WK) = text prior still wins.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_visual_counterfact_all_open_block_greedy_heads import (  # noqa: E402
    ROLE_QUERY_KEY,
    ROLE_SUMMARY,
    build_block_map,
    load_greedy_sets,
    patch_all_open_per_query_head_blocks,
    score_p_wk_from_lp,
)
from run_visual_counterfact_easy_cumulative_layer_open import find_roles  # noqa: E402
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
    / "visual_counterfact_greedy_transfer_cf_noise"
)

NOISE_LEVELS = (("cf_clear", 0.0), ("cf_noise320", 320.0))


def add_pixel_gauss(img, sigma: float, seed: int):
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    from PIL import Image

    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


@torch.no_grad()
def run_score(model, processor, prompt, image, span, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out, inputs
    return sc


def score_setting(
    model,
    processor,
    prompt,
    image,
    obj: str,
    wk_answers,
    cf_answer,
    role_greedy: dict,
):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    ids = inputs["input_ids"][0].tolist()
    del inputs
    labels = [processor.tokenizer.decode([i]) for i in ids]
    span = find_token_span(processor.tokenizer, ids, obj)
    if not span:
        raise RuntimeError(f"object span not found for {obj!r} (image={image is not None})")
    roles = find_roles(labels, span)
    non_obj = [i for i in range(len(ids)) if i not in set(span)]

    block_maps = {
        "block_greedy_last": build_block_map(roles, "last", role_greedy["last"]),
        "block_greedy_im_start": build_block_map(
            roles, "im_start", role_greedy["im_start"]
        ),
        "block_greedy_im_end": build_block_map(
            roles, "im_end_user", role_greedy["im_end_user"]
        ),
        "block_greedy_qmark": build_block_map(roles, "qmark", role_greedy["qmark"]),
    }
    union: dict[int, set[tuple[int, int]]] = {}
    for bm in block_maps.values():
        for qi, hs in bm.items():
            union.setdefault(qi, set()).update(hs)
    block_maps["block_greedy_all_roles"] = union

    results = {}
    results["baseline"] = run_score(
        model, processor, prompt, image, span, wk_answers, cf_answer, nullcontext()
    )
    results["isolate"] = run_score(
        model,
        processor,
        prompt,
        image,
        span,
        wk_answers,
        cf_answer,
        patch_token_reads_object(span, set()),
    )
    results["all_open"] = run_score(
        model,
        processor,
        prompt,
        image,
        span,
        wk_answers,
        cf_answer,
        patch_token_reads_object(span, set(non_obj)),
    )
    for cname, bmap in block_maps.items():
        results[cname] = run_score(
            model,
            processor,
            prompt,
            image,
            span,
            wk_answers,
            cf_answer,
            patch_all_open_per_query_head_blocks(span, bmap),
        )
    return {
        "scores": {k: float(v["p2_wk"]) for k, v in results.items()},
        "wk_ok": {k: bool(v["wk_ok"]) for k, v in results.items()},
        "roles": {k: roles.get(k) for k in ROLE_QUERY_KEY.values()},
        "n_tokens": len(ids),
        "object_span": span,
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=1024)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    greedy_by_role = load_greedy_sets()
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    settings = ["no_img", "cf_clear", f"cf_noise{int(args.noise_sigma)}"]
    conditions = [
        "baseline",
        "isolate",
        "all_open",
        "block_greedy_last",
        "block_greedy_im_start",
        "block_greedy_im_end",
        "block_greedy_qmark",
        "block_greedy_all_roles",
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "Transfer no_img KO greedy (L,h) onto CF images; "
                    "all-open + block those heads on role queries"
                ),
                "settings": settings,
                "conditions": conditions,
                "noise_sigma": args.noise_sigma,
                "greedy_sources": {k: str(v) for k, v in ROLE_SUMMARY.items()},
                "n_tasks": len(tasks),
            },
            indent=2,
        )
    )

    print(
        f"greedy transfer → CF noise  n={len(tasks)} settings={settings}",
        flush=True,
    )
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
            seed = stable_seed(ex["row_idx"], "cf_noise_transfer", args.noise_sigma)
            cf_clear = cf0.copy()
            cf_noisy = add_pixel_gauss(cf0, args.noise_sigma, seed)

            images = {
                "no_img": None,
                "cf_clear": cf_clear,
                f"cf_noise{int(args.noise_sigma)}": cf_noisy,
            }

            print(f"\n######## {obj} ########", flush=True)
            for r, gs in role_greedy.items():
                heads = ", ".join(f"L{L}H{h}" for L, h in gs) if gs else "(empty)"
                print(f"  greedy {r:12s}: n={len(gs)} | {heads}", flush=True)

            by_setting = {}
            for setting, image in images.items():
                print(f"  --- setting={setting} ---", flush=True)
                rec = score_setting(
                    model,
                    processor,
                    prompt,
                    image,
                    obj,
                    ex["wk_answers"],
                    ex["cf_answer"],
                    role_greedy,
                )
                by_setting[setting] = rec
                sc = rec["scores"]
                print(
                    f"    base={sc['baseline']:.3f} iso={sc['isolate']:.3f} "
                    f"all={sc['all_open']:.3f} "
                    f"−all4={sc['block_greedy_all_roles']:.3f} "
                    f"Δhide={sc['all_open']-sc['block_greedy_all_roles']:+.3f}",
                    flush=True,
                )
                for cond, pwk in sc.items():
                    fout.write(
                        json.dumps(
                            {
                                "object": obj,
                                "row_idx": t["row_idx"],
                                "setting": setting,
                                "condition": cond,
                                "p2_wk": pwk,
                                "wk_ok": rec["wk_ok"][cond],
                            }
                        )
                        + "\n"
                    )

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "wk_answer": ex["wk_answer"],
                "cf_answer": ex["cf_answer"],
                "greedy_sets": {
                    r: [[L, h] for L, h in gs] for r, gs in role_greedy.items()
                },
                "by_setting": {
                    s: {
                        "scores": v["scores"],
                        "wk_ok": v["wk_ok"],
                        "n_tokens": v["n_tokens"],
                    }
                    for s, v in by_setting.items()
                },
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    # markdown summary
    lines = [
        "# Transfer: no_img KO greedy → CF (+noise)",
        "",
        "Greedy `(L,h)` from no_img role-narrow knockout; applied as "
        "**all_open + block those heads** on each image setting.",
        "",
        "| Task | setting | baseline | isolate | all_open | −all4 greedy | hide Δ |",
        "|------|---------|----------|---------|----------|--------------|--------|",
    ]
    for s in all_summaries:
        for setting in settings:
            sc = s["by_setting"][setting]["scores"]
            hide = sc["all_open"] - sc["block_greedy_all_roles"]
            lines.append(
                f"| {s['object']} | {setting} | {sc['baseline']:.3f} | "
                f"{sc['isolate']:.3f} | {sc['all_open']:.3f} | "
                f"{sc['block_greedy_all_roles']:.3f} | {hide:+.3f} |"
            )
    lines += ["", "## Per-role block on cf_noise", ""]
    noise_key = f"cf_noise{int(args.noise_sigma)}"
    lines += [
        "| Task | −last | −im_start | −im_end | −qmark | −all4 |",
        "|------|-------|-----------|---------|--------|-------|",
    ]
    for s in all_summaries:
        sc = s["by_setting"][noise_key]["scores"]
        lines.append(
            f"| {s['object']} | {sc['block_greedy_last']:.3f} | "
            f"{sc['block_greedy_im_start']:.3f} | "
            f"{sc['block_greedy_im_end']:.3f} | "
            f"{sc['block_greedy_qmark']:.3f} | "
            f"{sc['block_greedy_all_roles']:.3f} |"
        )

    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
