#!/usr/bin/env python3
"""Generic-"object" prompt vs named object: does text prior disappear?

Prompt variants
---------------
  named:   What color is this {banana}? ...
  generic: What color is this object? ...

Image settings
--------------
  no_img, gauss480, WK_clear, CF_clear,
  WK_noisy@σ, CF_noisy@σ  (σ ∈ {160,240,320} by default)

Metric: 2-way P(WK color) / prefer_wk / visual_ok (image-true when applicable).

Hypothesis: with named prompt, no_img/gauss → high P(WK) (prior from text).
With generic "object", that prior should collapse; clear/noisy CF sticky should ease.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    add_shared_noise,
    answer_forms,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    resize_pair,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_generic_object_prompt"
)


def make_prompt(obj_in_prompt: str) -> str:
    return (
        f"Look at the image carefully. What color is this {obj_in_prompt}? "
        "Answer with one color word."
    )


@torch.no_grad()
def score_p_wk(model, processor, image, prompt, wk_answers, cf_answer):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, use_cache=True)
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    tok = processor.tokenizer

    def score_form_joint(form_ids: list[int]) -> float:
        joint = float(lp0[form_ids[0]].item())
        if len(form_ids) == 1:
            return joint
        pre = model(**inputs, use_cache=True)
        past = pre.past_key_values
        del pre
        for j, tid in enumerate(form_ids[:-1]):
            step = model(
                input_ids=torch.tensor([[tid]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values
            dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
            joint += float(dist[form_ids[j + 1]].item())
            del step
        return joint

    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
            joint = score_form_joint(fids)
            if best is None or joint > best:
                best = joint
        return float(best)

    wk_scores = [score_one(a) for a in wk_answers]
    if len(wk_scores) == 1:
        wk_lp = wk_scores[0]
    else:
        wk_lp = float(torch.logsumexp(torch.tensor(wk_scores, dtype=torch.float64), 0))
    cf_lp = score_one(cf_answer)
    margin = cf_lp - wk_lp  # >0 prefer CF
    p2_wk = float(1.0 / (1.0 + np.exp(margin)))
    del out
    return {
        "wk_logprob": wk_lp,
        "cf_logprob": cf_lp,
        "margin_cf_minus_wk": margin,
        "p2_wk": p2_wk,
        "prefer_wk": wk_lp > cf_lp,
    }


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
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--sigma_pure", type=float, default=480.0)
    p.add_argument("--noise_sigmas", nargs="+", type=int, default=[160, 240, 320])
    p.add_argument(
        "--prompt_modes",
        nargs="+",
        default=["named", "generic"],
        help="named = real object name; generic = literal 'object'",
    )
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n": len(examples),
                "frac": args.frac,
                "prompt_modes": args.prompt_modes,
                "noise_sigmas": args.noise_sigmas,
                "sigma_pure": args.sigma_pure,
                "settings": [
                    "no_img",
                    "gauss480",
                    "WK_clear",
                    "CF_clear",
                    *[f"WK_noisy_σ{s}" for s in args.noise_sigmas],
                    *[f"CF_noisy_σ{s}" for s in args.noise_sigmas],
                ],
                "named_prompt": make_prompt("{object}"),
                "generic_prompt": make_prompt("object"),
            },
            indent=2,
        )
    )

    print(
        f"generic-object prompt probe n={len(examples)} modes={args.prompt_modes} "
        f"noise={args.noise_sigmas}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.eval()

    rows = []
    t0 = time.time()
    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for i, ex in enumerate(examples):
            wk0 = decode_image(ex["original_image"])
            cf0 = decode_image(ex["counterfact_image"])
            wk0, cf0 = resize_pair(wk0, cf0, args.max_side)
            gauss = pure_gauss_image(
                wk0.size,
                sigma=args.sigma_pure,
                seed=stable_seed(ex["row_idx"], "gauss480"),
            )

            # build image conditions: (setting_name, image, visual_side)
            # visual_side: None | "WK" | "CF"
            conditions = [
                ("no_img", None, None),
                ("gauss480", gauss, None),
                ("WK_clear", wk0, "WK"),
                ("CF_clear", cf0, "CF"),
            ]
            for sigma in args.noise_sigmas:
                wk_n, cf_n = add_shared_noise(
                    wk0,
                    cf0,
                    sigma,
                    seed=stable_seed(ex["row_idx"], "noise", sigma, args.seed),
                )
                conditions.append((f"WK_noisy_σ{sigma}", wk_n, "WK"))
                conditions.append((f"CF_noisy_σ{sigma}", cf_n, "CF"))

            prompts = {}
            if "named" in args.prompt_modes:
                prompts["named"] = make_prompt(ex["object"])
            if "generic" in args.prompt_modes:
                prompts["generic"] = make_prompt("object")

            for pmode, prompt in prompts.items():
                for setting, image, vis_side in conditions:
                    sc = score_p_wk(
                        model,
                        processor,
                        image,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                    )
                    if vis_side == "WK":
                        visual_ok = bool(sc["prefer_wk"])
                        p_visual = sc["p2_wk"]
                    elif vis_side == "CF":
                        visual_ok = not bool(sc["prefer_wk"])
                        p_visual = 1.0 - sc["p2_wk"]
                    else:
                        visual_ok = None
                        p_visual = None

                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
                        "prompt_mode": pmode,
                        "setting": setting,
                        "visual_side": vis_side,
                        "prompt": prompt,
                        **sc,
                        "visual_ok": visual_ok,
                        "p_visual": p_visual,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)

            # progress: no_img named vs generic
            def grab(pmode, setting):
                return next(
                    (
                        r
                        for r in rows
                        if r["row_idx"] == ex["row_idx"]
                        and r["prompt_mode"] == pmode
                        and r["setting"] == setting
                    ),
                    None,
                )

            n_named = grab("named", "no_img")
            n_gen = grab("generic", "no_img")
            cf_named = grab("named", "CF_clear")
            cf_gen = grab("generic", "CF_clear")
            msg = f"  [{i+1}/{len(examples)}] {ex['object'][:22]:22s}"
            if n_named and n_gen:
                msg += f" no_img P(WK) named={n_named['p2_wk']:.2f} gen={n_gen['p2_wk']:.2f}"
            if cf_named and cf_gen:
                msg += (
                    f" | CF_clear sticky named={cf_named['prefer_wk']} "
                    f"gen={cf_gen['prefer_wk']}"
                )
            msg += f" t={time.time()-t0:.0f}s"
            print(msg, flush=True)

    summarize(rows, args.out_dir)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, out_dir: Path):
    by = defaultdict(list)
    for r in rows:
        by[(r["prompt_mode"], r["setting"])].append(r)

    summary = []
    for (pmode, setting), rs in sorted(by.items()):
        entry = {
            "prompt_mode": pmode,
            "setting": setting,
            "n": len(rs),
            "mean_p2_wk": float(np.mean([r["p2_wk"] for r in rs])),
            "wk_rate": float(np.mean([r["prefer_wk"] for r in rs])),
            "mean_margin": float(np.mean([r["margin_cf_minus_wk"] for r in rs])),
        }
        vis = [r["visual_ok"] for r in rs if r["visual_ok"] is not None]
        if vis:
            entry["acc_visual"] = float(np.mean(vis))
            entry["mean_p_visual"] = float(
                np.mean([r["p_visual"] for r in rs if r["p_visual"] is not None])
            )
        # sticky only meaningful on CF images
        if rs[0]["visual_side"] == "CF":
            entry["cf_sticky_wk_rate"] = float(np.mean([r["prefer_wk"] for r in rs]))
        summary.append(entry)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # paired named vs generic deltas on shared settings
    paired = defaultdict(dict)
    for r in rows:
        paired[(r["setting"], r["row_idx"])][r["prompt_mode"]] = r
    deltas = defaultdict(list)
    for (setting, rid), d in paired.items():
        if "named" in d and "generic" in d:
            deltas[setting].append(
                {
                    "d_p2_wk": d["generic"]["p2_wk"] - d["named"]["p2_wk"],
                    "named_prefer_wk": d["named"]["prefer_wk"],
                    "generic_prefer_wk": d["generic"]["prefer_wk"],
                }
            )
    delta_sum = []
    for setting, xs in sorted(deltas.items()):
        delta_sum.append(
            {
                "setting": setting,
                "n": len(xs),
                "mean_d_p2_wk_generic_minus_named": float(
                    np.mean([x["d_p2_wk"] for x in xs])
                ),
                "named_wk_rate": float(np.mean([x["named_prefer_wk"] for x in xs])),
                "generic_wk_rate": float(np.mean([x["generic_prefer_wk"] for x in xs])),
            }
        )
    (out_dir / "named_vs_generic.json").write_text(json.dumps(delta_sum, indent=2))

    print("\n=== mean P(WK) / WK rate ===", flush=True)
    print(
        f"{'prompt':8s} {'setting':16s} {'P(WK)':>7} {'WKrate':>7} {'accVis':>7} {'sticky':>7}",
        flush=True,
    )
    for s in summary:
        acc = f"{s['acc_visual']:.3f}" if "acc_visual" in s else "   -  "
        sticky = (
            f"{s['cf_sticky_wk_rate']:.3f}" if "cf_sticky_wk_rate" in s else "   -  "
        )
        print(
            f"{s['prompt_mode']:8s} {s['setting']:16s} "
            f"{s['mean_p2_wk']:7.3f} {s['wk_rate']:7.3f} {acc:>7} {sticky:>7}",
            flush=True,
        )

    print("\n=== generic − named (ΔP(WK)) ===", flush=True)
    for s in delta_sum:
        print(
            f"  {s['setting']:16s} ΔP={s['mean_d_p2_wk_generic_minus_named']:+.3f}  "
            f"WKrate named={s['named_wk_rate']:.3f} → gen={s['generic_wk_rate']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
