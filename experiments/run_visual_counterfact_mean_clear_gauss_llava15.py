#!/usr/bin/env python3
"""LLaVA-1.5: mean_train(h_clear − h_Gauss480) → steer 25% color test.

Train 75% / test 25% color (stable seed). Shared v[L] = mean over train pairs
of 0.5*((h_wk_clear−h_G)+(h_cf_clear−h_G)). Apply same v to both roles at each σ.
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
from run_visual_counterfact_noisy_minus_gauss_llava15 import last_hs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "unclear_experiments_llava15" / "visual_counterfact_mean_clear_minus_gauss_train75"


def split_ids(all_ids, train_frac: float, seed: int):
    rng = np.random.default_rng(stable_seed(seed, "color", "train75_split", train_frac))
    ids = sorted(all_ids)
    n_train = max(1, int(round(len(ids) * train_frac)))
    train = sorted(rng.choice(ids, size=n_train, replace=False).tolist())
    train_set = set(train)
    test = [i for i in ids if i not in train_set]
    return train, test


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["config"], int(r["row_idx"]), int(r["sigma"])))
    return done


def summarize(jsonl: Path, configs, sigmas):
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((r["config"], int(r["sigma"])), []).append(r)
    rows = []
    for cfg in configs:
        for sigma in sigmas:
            rs = by.get((cfg["name"], int(sigma)), [])
            if not rs:
                continue
            rows.append(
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
    return rows


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_LLAVA)
    p.add_argument("--layers", nargs="+", type=int, default=[16, 18, 20, 24, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[5.0, 7.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 160, 240, 320, 400, 480])
    p.add_argument("--train_frac", type=float, default=0.75)
    p.add_argument("--out_dir", type=Path, default=OUT)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, "color")}
    train_ids, test_ids = split_ids(list(examples), args.train_frac, args.seed)
    (args.out_dir / "split.json").write_text(
        json.dumps(
            {
                "train_frac": args.train_frac,
                "n_train": len(train_ids),
                "n_test": len(test_ids),
                "train_ids": train_ids,
                "test_ids": test_ids,
                "seed": args.seed,
            },
            indent=2,
        )
    )
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"mean_clearG|L{L}|g{g:g}", "layer": L, "gamma": g})

    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(args.model_path),
                "vector": "mean_train 0.5*((h_wk_clear-h_G480)+(h_cf_clear-h_G480))",
                "layers": args.layers,
                "gammas": args.gammas,
                "sigmas": args.sigmas,
                "train_frac": args.train_frac,
                "n_train": len(train_ids),
                "n_test": len(test_ids),
            },
            indent=2,
        )
    )

    print(
        f"LLaVA mean clear−G480 train={len(train_ids)} test={len(test_ids)} "
        f"layers={args.layers} gammas={args.gammas} sigmas={args.sigmas}",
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

    # ----- train: fit mean v -----
    v_path = args.out_dir / "mean_v.pt"
    if v_path.exists():
        print(f"Loading cached mean v from {v_path}", flush=True)
        blob = torch.load(v_path, map_location="cpu", weights_only=False)
        mean_v = {int(k): blob["mean_v"][k] for k in blob["mean_v"]}
    else:
        print(f"=== Extract train clear−G480 n={len(train_ids)} ===", flush=True)
        acc = {L: [] for L in args.layers}
        t0 = time.time()
        for j, rid in enumerate(train_ids):
            ex = examples[rid]
            prompt = make_prompt(
                "color", ex["object"], ex["wk_answer"], ex["cf_answer"], rid, args.seed
            )
            orig, cfimg = resize_pair(
                decode_image(ex["original_image"]),
                decode_image(ex["counterfact_image"]),
                args.max_side,
            )
            gauss = pure_gauss_image(
                orig.size, 480, stable_seed(args.seed, "color", rid, 480, "pure")
            )
            h_g = last_hs(model, processor, gauss, prompt, args.layers)
            h_wk = last_hs(model, processor, orig, prompt, args.layers)
            h_cf = last_hs(model, processor, cfimg, prompt, args.layers)
            for L in args.layers:
                v = 0.5 * ((h_wk[L] - h_g[L]) + (h_cf[L] - h_g[L]))
                acc[L].append(v)
            if (j + 1) % 20 == 0 or j + 1 == len(train_ids):
                print(
                    f"  train {j+1}/{len(train_ids)} "
                    f"{(j+1)/max(time.time()-t0,1):.2f} pair/s",
                    flush=True,
                )
        mean_v = {
            L: torch.stack(acc[L]).mean(0).contiguous() for L in args.layers
        }
        norms = {str(L): float(mean_v[L].norm().item()) for L in args.layers}
        torch.save({"mean_v": {str(L): mean_v[L] for L in args.layers}, "norms": norms}, v_path)
        print("mean_v norms", norms, flush=True)

    # ----- test -----
    jsonl = args.out_dir / "pair_results.jsonl"
    done = load_done(jsonl)
    print(f"=== Test n={len(test_ids)} configs={len(configs)} ===", flush=True)
    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for j, rid in enumerate(test_ids):
            ex = examples[rid]
            prompt = make_prompt(
                "color", ex["object"], ex["wk_answer"], ex["cf_answer"], rid, args.seed
            )
            orig, cfimg = resize_pair(
                decode_image(ex["original_image"]),
                decode_image(ex["counterfact_image"]),
                args.max_side,
            )
            for sigma in args.sigmas:
                need = [c for c in configs if (c["name"], rid, int(sigma)) not in done]
                if not need:
                    continue
                img_wk, img_cf = add_shared_noise(
                    orig, cfimg, sigma, stable_seed(args.seed, "color", rid, sigma, "gauss")
                )
                sc_wk_base = score_answers_llava(
                    model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                )
                sc_cf_base = score_answers_llava(
                    model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                )
                for cfg in need:
                    if cfg["name"] == "baseline":
                        sc_wk, sc_cf = sc_wk_base, sc_cf_base
                    else:
                        L, g = cfg["layer"], cfg["gamma"]
                        hooks = []
                        try:
                            h = MeanAddHook(mean_v[L], g)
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
                            h = MeanAddHook(mean_v[L], g)
                            h.attach(layer_modules[L - 1])
                            hooks.append(h)
                            sc_cf = score_answers_llava(
                                model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                        finally:
                            for hk in hooks:
                                hk.detach()
                    rec = {
                        "split": "color",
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
                        "vector": "mean_train(clear-G480)",
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((cfg["name"], rid, int(sigma)))
                    n_run += 1
            if (j + 1) % 5 == 0 or j + 1 == len(test_ids):
                print(
                    f"  test {j+1}/{len(test_ids)} ran={n_run} "
                    f"{n_run/max(time.time()-t0,1):.2f} cfg/s",
                    flush=True,
                )

    summary = summarize(jsonl, configs, args.sigmas)
    (args.out_dir / "summary.json").write_text(json.dumps({"color": summary}, indent=2))
    lines = [
        "# LLaVA mean_train(clear−G480) → 25% color test\n",
        f"train={len(train_ids)} test={len(test_ids)} layers={args.layers} gammas={args.gammas}\n",
        "| config | σ | n | accWK | accCF | paired | V | B |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        print(
            f"SUM color {row['config']:22s} σ={row['sigma']:3d} n={row['n']:3d} "
            f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} paired={row['paired']:.3f}",
            flush=True,
        )
        lines.append(
            f"| {row['config']} | {row['sigma']} | {row['n']} | {row['accWK']:.3f} | "
            f"{row['accCF']:.3f} | {row['paired']:.3f} | {row['V']:.2f} | {row['B']:.2f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
