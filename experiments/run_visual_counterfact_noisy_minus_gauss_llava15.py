#!/usr/bin/env python3
"""LLaVA-1.5-7B VC: v = h_noisy(σ) - h_pureGauss480 on same noisy image.

Sweeps layers × gammas on color/size (frac subsample) to pick best setting.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from run_llava15_steer_common import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_LLAVA,
    MeanAddHook,
    build_llava_inputs,
    get_llava_layers,
    load_llava,
    pure_gauss_image,
    score_answers_llava,
)
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    add_shared_noise,
    decode_image,
    load_dataset_examples,
    make_prompt,
    resize_pair,
    stable_seed,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "unclear_experiments_llava15" / "visual_counterfact_noisy_minus_gauss"


@torch.no_grad()
def last_hs(model, processor, image, prompt, layers):
    inputs = build_llava_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out, inputs
    return hs


@torch.no_grad()
def score_with_optional_hs(model, processor, image, prompt, wk_answers, cf_answer, layers=None):
    """Prefill once: optional HS extract + answer scores from same forward."""
    inputs = build_llava_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=True)
    hs = None
    if layers is not None:
        hs = {
            int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
            for L in layers
        }
    # reuse score path via logits/KV from this out — call score_answers for simplicity
    del out, inputs
    sc = score_answers_llava(model, processor, image, prompt, wk_answers, cf_answer)
    return hs, sc


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["split"], r["config"], int(r["row_idx"]), int(r["sigma"])))
    return done


def summarize(jsonl: Path, splits, configs, sigmas):
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((r["split"], r["config"], int(r["sigma"])), []).append(r)
    out = {}
    for split in splits:
        out[split] = []
        for cfg in configs:
            for sigma in sigmas:
                rs = by.get((split, cfg["name"], int(sigma)), [])
                if not rs:
                    continue
                out[split].append(
                    {
                        "config": cfg["name"],
                        "sigma": sigma,
                        "n": len(rs),
                        "accWK": float(np.mean([x["wk_ok"] for x in rs])),
                        "accCF": float(np.mean([x["cf_ok"] for x in rs])),
                        "paired": float(np.mean([x["wk_ok"] and x["cf_ok"] for x in rs])),
                        "V": float(np.mean([x["V"] for x in rs])),
                        "B": float(np.mean([x["B"] for x in rs])),
                    }
                )
    return out


def pick_best(summary: dict):
    """Pick layer/gamma maximizing mean paired at hard noise (σ320) across splits, then overall."""
    # aggregate by config over splits at each sigma
    by_cfg = {}
    for split, rows in summary.items():
        for r in rows:
            if r["config"] == "baseline":
                continue
            by_cfg.setdefault(r["config"], {}).setdefault(r["sigma"], []).append(r["paired"])
    ranked = []
    for cfg, smap in by_cfg.items():
        hard = float(np.mean(smap.get(320, [0.0])))
        mid = float(np.mean(smap.get(240, [0.0])))
        allp = float(np.mean([np.mean(v) for v in smap.values()]))
        ranked.append((hard, mid, allp, cfg))
    ranked.sort(reverse=True)
    return ranked


def run_split(args, split, model, processor, layer_modules, configs):
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, split)}
    all_ids = sorted(examples)
    rng = np.random.default_rng(stable_seed(args.seed, split, "llava_frac", args.frac))
    n_keep = max(1, int(round(len(all_ids) * args.frac)))
    chosen = sorted(rng.choice(all_ids, size=n_keep, replace=False).tolist())
    print(
        f"\n######## LLaVA15 noisy-v {split} n={len(chosen)}/{len(all_ids)} "
        f"layers={args.layers} gammas={args.gammas} ########",
        flush=True,
    )

    jsonl = args.out_dir / "pair_results.jsonl"
    done = load_done(jsonl)
    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for j, rid in enumerate(chosen):
            ex = examples[rid]
            prompt = make_prompt(
                split, ex["object"], ex["wk_answer"], ex["cf_answer"], rid, args.seed
            )
            orig, cfimg = resize_pair(
                decode_image(ex["original_image"]),
                decode_image(ex["counterfact_image"]),
                args.max_side,
            )
            gauss = pure_gauss_image(
                orig.size, 480, stable_seed(args.seed, split, rid, 480, "pure")
            )
            h_g = last_hs(model, processor, gauss, prompt, args.layers)
            for sigma in args.sigmas:
                need = [c for c in configs if (split, c["name"], rid, int(sigma)) not in done]
                if not need:
                    continue
                img_wk, img_cf = add_shared_noise(
                    orig, cfimg, sigma, stable_seed(args.seed, split, rid, sigma, "gauss")
                )
                hs_wk = last_hs(model, processor, img_wk, prompt, args.layers)
                hs_cf = last_hs(model, processor, img_cf, prompt, args.layers)
                sc_wk_base = score_answers_llava(
                    model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                )
                sc_cf_base = score_answers_llava(
                    model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                )
                vecs = {
                    L: {
                        "wk": (hs_wk[L] - h_g[L]).contiguous(),
                        "cf": (hs_cf[L] - h_g[L]).contiguous(),
                    }
                    for L in args.layers
                }
                for cfg in need:
                    if cfg["name"] == "baseline":
                        sc_wk, sc_cf = sc_wk_base, sc_cf_base
                    else:
                        L, g = cfg["layer"], cfg["gamma"]
                        hooks = []
                        try:
                            h = MeanAddHook(vecs[L]["wk"], g)
                            h.attach(layer_modules[L - 1])
                            hooks.append(h)
                            sc_wk = score_answers_llava(
                                model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                        finally:
                            for hk in hooks:
                                hk.detach()
                            hooks.clear()
                        try:
                            h = MeanAddHook(vecs[L]["cf"], g)
                            h.attach(layer_modules[L - 1])
                            hooks.append(h)
                            sc_cf = score_answers_llava(
                                model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                        finally:
                            for hk in hooks:
                                hk.detach()
                    rec = {
                        "split": split,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "row_idx": rid,
                        "object": ex["object"],
                        "sigma": sigma,
                        "margin_wk": sc_wk["margin"],
                        "margin_cf": sc_cf["margin"],
                        "B": 0.5 * (sc_cf["margin"] + sc_wk["margin"]),
                        "V": 0.5 * (sc_cf["margin"] - sc_wk["margin"]),
                        "wk_ok": bool(sc_wk["margin"] < 0),
                        "cf_ok": bool(sc_cf["margin"] > 0),
                        "vector": "h_noisy - h_pureGauss480",
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((split, cfg["name"], rid, int(sigma)))
                    n_run += 1
            if (j + 1) % 2 == 0:
                print(
                    f"  {split} pair {j+1}/{len(chosen)} ran={n_run} "
                    f"{n_run/max(time.time()-t0,1):.2f} cfg/s",
                    flush=True,
                )
    return summarize(jsonl, [split], configs, args.sigmas)[split]


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_LLAVA)
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument("--layers", nargs="+", type=int, default=[20, 24, 28, 30, 31, 32])
    p.add_argument("--gammas", nargs="+", type=float, default=[3.0, 5.0, 7.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 160, 240, 320])
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--out_dir", type=Path, default=OUT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"noisy_v|L{L}|g{g:g}", "layer": L, "gamma": g})

    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(args.model_path),
                "vector": "h_noisy(sigma) - h_pureGauss480",
                "splits": args.splits,
                "layers": args.layers,
                "gammas": args.gammas,
                "sigmas": args.sigmas,
                "frac": args.frac,
                "seed": args.seed,
            },
            indent=2,
        )
    )

    print(
        f"LLaVA15 VC noisy-minus-gauss layers={args.layers} gammas={args.gammas} "
        f"frac={args.frac} n_cfg={len(configs)}",
        flush=True,
    )
    print("Loading LLaVA...", flush=True)
    model, processor = load_llava(args.model_path, device=0)
    layer_modules = get_llava_layers(model)
    n_layers = len(layer_modules)
    print(f"n_transformer_layers={n_layers}", flush=True)
    for L in args.layers:
        if L < 1 or L > n_layers:
            raise RuntimeError(f"layer {L} out of range 1..{n_layers}")

    summary = {}
    for split in args.splits:
        summary[split] = run_split(args, split, model, processor, layer_modules, configs)
        # print SUM lines
        for row in summary[split]:
            print(
                f"SUM {split} {row['config']:18s} σ={row['sigma']:3d} n={row['n']:3d} "
                f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} paired={row['paired']:.3f}",
                flush=True,
            )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    ranked = pick_best(summary)
    best = {
        "ranked": [
            {"config": c, "paired_s320": h, "paired_s240": m, "paired_mean": a}
            for h, m, a, c in ranked[:10]
        ],
        "best_config": ranked[0][3] if ranked else None,
    }
    (args.out_dir / "best.json").write_text(json.dumps(best, indent=2))
    print("BEST", json.dumps(best, indent=2), flush=True)
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
