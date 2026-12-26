#!/usr/bin/env python3
"""Noisy WK vs noisy CF under object bidirectional isolation.

Hypothesis
----------
After cutting object↔rest attention (prior routing cleaned), both WK and CF
images must answer from vision alone → at the same σ, visual accuracy on
noisy-WK and noisy-CF should be similar.

Without isolation, noisy-CF is sticky-WK while noisy-WK stays high.

Configs: baseline | bidirectional
Images:  WK and CF with shared Gaussian noise σ ∈ {0,160,240,320}
Metric:  prefer image-true color (WK color on WK img; CF color on CF img)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
from run_visual_counterfact_isolate_object import score  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    add_shared_noise,
    decode_image,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_isolate_noisy_wk_cf"
)
SIGMAS = (0, 160, 240, 320)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sigmas", nargs="+", type=int, default=list(SIGMAS))
    p.add_argument("--max_side", type=int, default=768)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = load_dataset_examples(args.dataset, "color")
    all_ids = [ex["row_idx"] for ex in examples]
    rng = np.random.default_rng(stable_seed(args.seed, "color", "frac", args.frac))
    n_keep = max(1, int(round(len(all_ids) * args.frac)))
    chosen = set(rng.choice(all_ids, size=n_keep, replace=False).tolist())
    examples = [ex for ex in examples if ex["row_idx"] in chosen]
    if args.limit:
        examples = examples[: args.limit]

    configs = ("baseline", "bidirectional")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n": len(examples),
                "frac": args.frac,
                "sigmas": args.sigmas,
                "configs": list(configs),
                "sides": ["WK", "CF"],
                "hypothesis": "under bidirectional isolation, noisy WK ≈ noisy CF visual acc",
            },
            indent=2,
        )
    )

    print(
        f"isolate + noisy WK/CF n={len(examples)} sigmas={args.sigmas}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    jsonl = args.out_dir / "pair_results.jsonl"
    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for i, ex in enumerate(examples):
            prompt = make_prompt(
                "color",
                ex["object"],
                ex["wk_answer"],
                ex["cf_answer"],
                ex["row_idx"],
                args.seed,
            )
            wk0 = decode_image(ex["original_image"])
            cf0 = decode_image(ex["counterfact_image"])
            wk0, cf0 = resize_pair(wk0, cf0, args.max_side)

            for sigma in args.sigmas:
                wk_img, cf_img = add_shared_noise(
                    wk0,
                    cf0,
                    sigma,
                    seed=stable_seed(ex["row_idx"], "noise", sigma, args.seed),
                )
                for side, image, visual_is_wk in (
                    ("WK", wk_img, True),
                    ("CF", cf_img, False),
                ):
                    # object span depends on multimodal tokenization (image size)
                    from run_visual_counterfact_lowrank_steer import build_chat_inputs

                    ids = build_chat_inputs(
                        model, processor, prompt, image, answer=None
                    )["input_ids"][0].tolist()
                    obj_span = find_token_span(tok, ids, ex["object"])
                    if not obj_span:
                        rec = {
                            "row_idx": ex["row_idx"],
                            "object": ex["object"],
                            "side": side,
                            "sigma": sigma,
                            "error": "object_span_not_found",
                        }
                        fout.write(json.dumps(rec) + "\n")
                        continue

                    for cfg in configs:
                        sc = score(
                            model,
                            processor,
                            image,
                            prompt,
                            ex["wk_answers"],
                            ex["cf_answer"],
                            obj_span,
                            mode=cfg,
                        )
                        # visual-correct: WK color on WK img, CF color on CF img
                        # wk_ok means prefer WK color over CF color
                        visual_ok = bool(sc["wk_ok"]) if visual_is_wk else (not bool(sc["wk_ok"]))
                        # margin: cf - wk; visual margin positive when prefer image color
                        if visual_is_wk:
                            visual_margin = -sc["margin"]  # prefer WK => positive
                            p_visual = sc["p2_wk"]
                        else:
                            visual_margin = sc["margin"]
                            p_visual = 1.0 - sc["p2_wk"]

                        rec = {
                            "row_idx": ex["row_idx"],
                            "object": ex["object"],
                            "wk": ex["wk_answer"],
                            "cf": ex["cf_answer"],
                            "side": side,
                            "sigma": int(sigma),
                            "config": cfg,
                            "n_obj_tok": len(obj_span),
                            "prefer_wk": bool(sc["wk_ok"]),
                            "margin_cf_minus_wk": sc["margin"],
                            "p2_wk": sc["p2_wk"],
                            "visual_ok": visual_ok,
                            "visual_margin": visual_margin,
                            "p_visual": p_visual,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        rows.append(rec)

            # progress at last sigma CF bidirectional vs baseline
            sub = [
                r
                for r in rows
                if r.get("row_idx") == ex["row_idx"] and r.get("sigma") == args.sigmas[-1]
            ]
            def grab(side, cfg):
                return next(
                    (r for r in sub if r.get("side") == side and r.get("config") == cfg),
                    None,
                )

            b_cf = grab("CF", "baseline")
            i_cf = grab("CF", "bidirectional")
            b_wk = grab("WK", "baseline")
            i_wk = grab("WK", "bidirectional")
            if b_cf and i_cf and b_wk and i_wk:
                print(
                    f"  [{i+1}/{len(examples)}] {ex['object'][:22]:22s} "
                    f"σ{args.sigmas[-1]} "
                    f"base WK_vis={b_wk['visual_ok']} CF_vis={b_cf['visual_ok']} | "
                    f"iso  WK_vis={i_wk['visual_ok']} CF_vis={i_cf['visual_ok']} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

    summarize(rows, args.out_dir, args.sigmas)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, out_dir: Path, sigmas):
    by = defaultdict(list)
    for r in rows:
        if r.get("error"):
            continue
        by[(r["config"], r["side"], int(r["sigma"]))].append(r)

    summary = []
    for cfg in ("baseline", "bidirectional"):
        for sigma in sigmas:
            wk = by.get((cfg, "WK", sigma), [])
            cf = by.get((cfg, "CF", sigma), [])
            if not wk or not cf:
                continue
            summary.append(
                {
                    "config": cfg,
                    "sigma": int(sigma),
                    "n": len(wk),
                    "acc_visual_WK": float(np.mean([r["visual_ok"] for r in wk])),
                    "acc_visual_CF": float(np.mean([r["visual_ok"] for r in cf])),
                    "gap_WK_minus_CF": float(
                        np.mean([r["visual_ok"] for r in wk])
                        - np.mean([r["visual_ok"] for r in cf])
                    ),
                    "mean_p_visual_WK": float(np.mean([r["p_visual"] for r in wk])),
                    "mean_p_visual_CF": float(np.mean([r["p_visual"] for r in cf])),
                    # sticky: on CF image, prefer WK color
                    "cf_sticky_wk_rate": float(np.mean([r["prefer_wk"] for r in cf])),
                }
            )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Visual accuracy (image-true color) ===", flush=True)
    print(
        f"{'config':16s} {'σ':>4}  {'accWK':>7}  {'accCF':>7}  {'gap':>7}  {'CF→WK sticky':>12}",
        flush=True,
    )
    for s in summary:
        print(
            f"{s['config']:16s} {s['sigma']:4d}  "
            f"{s['acc_visual_WK']:7.3f}  {s['acc_visual_CF']:7.3f}  "
            f"{s['gap_WK_minus_CF']:+7.3f}  {s['cf_sticky_wk_rate']:12.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
