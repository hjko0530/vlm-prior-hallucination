#!/usr/bin/env python3
"""Leave-one-out token block on CF images: which query leaks text prior?

Base: all non-object queries → object (all_open). Trial: block ONE query index.
Rank by ΔP(WK) = base − trial.

Settings: no_img | CF_clear | CF_noise320 (default σ=320).
Prompt: named color MCQ with image (make_prompt).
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
from PIL import Image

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
    / "visual_counterfact_cf_noise_single_token_block"
)


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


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
    model,
    processor,
    prompt,
    image,
    wk_answers,
    cf_answer,
    span,
    allowed: set[int] | None,
):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    ctx = (
        nullcontext()
        if allowed is None
        else patch_token_reads_object(span, allowed)
    )
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out, inputs
    return sc


def run_setting(
    model,
    processor,
    prompt,
    image,
    ex,
    obj,
    setting: str,
):
    tok = processor.tokenizer
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][
        0
    ].tolist()
    labels = [tok.decode([i]) for i in ids]
    span = find_token_span(tok, ids, obj)
    if not span:
        raise RuntimeError(f"no span for {obj} setting={setting}")
    roles = find_roles(labels, span)
    obj_set = set(span)
    all_q = {i for i in range(len(ids)) if i not in obj_set}

    base = score_with_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], span, all_q
    )
    iso = score_with_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], span, set()
    )
    room = base["p2_wk"] - iso["p2_wk"]

    rows = []
    for qi in sorted(all_q):
        trial = all_q - {qi}
        sc = score_with_allowed(
            model,
            processor,
            prompt,
            image,
            ex["wk_answers"],
            ex["cf_answer"],
            span,
            trial,
        )
        drop = base["p2_wk"] - sc["p2_wk"]
        rows.append(
            {
                "setting": setting,
                "object": obj,
                "query_idx": qi,
                "token": labels[qi],
                "role_label": token_role_label(qi, roles, span),
                "is_functional": token_role_label(qi, roles, span) in CASCADE_ROLES,
                "p2_wk": sc["p2_wk"],
                "delta_vs_base": drop,
                "frac_of_room": drop / room if room > 1e-6 else None,
                "wk_ok": sc["wk_ok"],
            }
        )

    rows.sort(key=lambda r: -r["delta_vs_base"])
    return {
        "setting": setting,
        "n_tokens": len(ids),
        "roles": roles,
        "base_p2_wk": base["p2_wk"],
        "iso_p2_wk": iso["p2_wk"],
        "room": room,
        "ranked_blocks": rows,
        "best_block": rows[0] if rows else None,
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
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument(
        "--settings",
        nargs="+",
        default=["no_img", "cf_clear", "cf_noise320"],
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": "leave-one-out query block from all_open on CF/no_img",
                "settings": args.settings,
                "noise_sigma": args.noise_sigma,
                "prompt": "make_prompt (Look at the image... color)",
            },
            indent=2,
        )
    )

    print(f"CF single-token block  n={len(task_specs)} settings={args.settings}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    all_tasks = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in task_specs:
            ex = examples[t["row_idx"]]
            obj = ex["object"]
            prompt = make_prompt(obj)

            wk0 = decode_image(ex["original_image"])
            cf0 = decode_image(ex["counterfact_image"])
            wk0, cf0 = resize_pair(wk0, cf0, args.max_side)
            seed = stable_seed(ex["row_idx"], "cf_single_token_block", args.noise_sigma)
            noise_key = f"cf_noise{int(args.noise_sigma)}"
            image_map = {
                "no_img": None,
                "cf_clear": cf0.copy(),
                noise_key: add_pixel_gauss(cf0, args.noise_sigma, seed),
            }

            print(f"\n######## {obj} ########", flush=True)
            by_setting = {}
            for setting in args.settings:
                if setting not in image_map:
                    print(f"  SKIP unknown setting {setting}", flush=True)
                    continue
                rec = run_setting(
                    model, processor, prompt, image_map[setting], ex, obj, setting
                )
                by_setting[setting] = rec
                print(
                    f"  [{setting}] base={rec['base_p2_wk']:.3f} "
                    f"iso={rec['iso_p2_wk']:.3f} room={rec['room']:.3f}",
                    flush=True,
                )
                print("    top-10 block:", flush=True)
                for r in rec["ranked_blocks"][:10]:
                    print(
                        f"      qi={r['query_idx']:2d} {r['token']!r:18s} "
                        f"{r['role_label']:16s} P={r['p2_wk']:.3f} "
                        f"Δ={r['delta_vs_base']:+.3f}",
                        flush=True,
                    )
                    fout.write(json.dumps(r) + "\n")

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "prompt": prompt,
                "by_setting": by_setting,
            }
            all_tasks.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )
            print(f"  t={time.time()-t0:.0f}s", flush=True)

    # summary md focused on cf_noise
    noise_key = f"cf_noise{int(args.noise_sigma)}"
    lines = [
        "# Leave-one-out token block on CF (+noise)",
        "",
        "Base = all_open. Block one query→object link; rank by ΔP(WK).",
        "",
    ]
    for setting in args.settings:
        lines.append(f"## {setting}")
        lines.append("")
        lines.append("| Task | base | best token | role | ΔP | frac room |")
        lines.append("|------|------|------------|------|-----|-----------|")
        for ts in all_tasks:
            if setting not in ts["by_setting"]:
                continue
            rec = ts["by_setting"][setting]
            b = rec["best_block"]
            if not b:
                continue
            frac = (
                f"{b['frac_of_room']:.2f}"
                if b["frac_of_room"] is not None
                else "—"
            )
            tok_s = b["token"].replace("|", "/").replace("\n", "\\n")
            lines.append(
                f"| {ts['object']} | {rec['base_p2_wk']:.3f} | {tok_s} | "
                f"{b['role_label']} | {b['delta_vs_base']:+.3f} | {frac} |"
            )
        lines.append("")

    (args.out_dir / "summary.md").write_text("\n".join(lines))
    (args.out_dir / "summary.json").write_text(json.dumps(all_tasks, indent=2))

    print(f"\n=== BEST BLOCK on {noise_key} ===", flush=True)
    for ts in all_tasks:
        if noise_key not in ts["by_setting"]:
            continue
        b = ts["by_setting"][noise_key]["best_block"]
        print(
            f"  {ts['object']:18s} block {b['token']!r:16s} "
            f"{b['role_label']:16s} Δ={b['delta_vs_base']:+.3f} "
            f"→P={b['p2_wk']:.3f}",
            flush=True,
        )

    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
