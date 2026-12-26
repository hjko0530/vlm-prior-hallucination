#!/usr/bin/env python3
"""Qwen2.5-VL-7B: v = h_noisy(σ) - h_pureGauss480, applied on the SAME noisy image.

Uses cached per-sigma HS from hs_triples_noise (same noise seed recipe as eval).
σ=0 reduces to clear-minus-gauss.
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
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    MeanAddHook,
    add_shared_noise,
    decode_image,
    get_layers,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    score_answers,
    stable_seed,
)

HERE = Path(__file__).resolve().parent
HS_DIR = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_prior_map_steer" / "hs_triples_noise"
DEFAULT_OUT = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_noisy_minus_gauss"


def _row(h, L: int) -> np.ndarray:
    t = h[L]
    if torch.is_tensor(t):
        t = t.float().numpy()
    return np.ascontiguousarray(np.squeeze(np.asarray(t, dtype=np.float32)))


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((r["split"], r["config"], int(r["row_idx"]), int(r["sigma"])))
    return done


def summarize(jsonl: Path, out_json: Path, configs, sigmas, split: str):
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") != split:
                    continue
                by.setdefault((r["config"], int(r["sigma"])), []).append(r)
    summary = []
    for cfg in configs:
        for sigma in sigmas:
            rs = by.get((cfg["name"], sigma), [])
            if not rs:
                continue
            summary.append(
                {
                    "split": split,
                    "config": cfg["name"],
                    "sigma": sigma,
                    "n": len(rs),
                    "accWK": float(np.mean([r["wk_ok"] for r in rs])),
                    "accCF": float(np.mean([r["cf_ok"] for r in rs])),
                    "paired": float(np.mean([r["wk_ok"] and r["cf_ok"] for r in rs])),
                    "V": float(np.mean([r["V"] for r in rs])),
                    "B": float(np.mean([r["B"] for r in rs])),
                }
            )
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_split(args, split: str, model, processor, layer_modules):
    out = args.out_dir / split
    out.mkdir(parents=True, exist_ok=True)
    g480_path = (
        HERE
        / "unclear_experiments_qwen2.5"
        / f"visual_counterfact_{split}_tsne_L15_L20_gauss480"
        / "h_pure_gauss480.pt"
    )
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, split)}
    packed = torch.load(g480_path, map_location="cpu", weights_only=False)
    h480 = {int(k): v for k, v in packed["by_row"].items()}

    hs_by_row = {}
    for path in sorted(HS_DIR.glob(f"{split}__*.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        rid = int(obj["row_idx"])
        if rid in examples and rid in h480:
            hs_by_row[rid] = obj
    all_ids = sorted(hs_by_row)
    frac = float(getattr(args, "frac", 1.0))
    if frac < 1.0:
        rng = np.random.default_rng(stable_seed(args.seed, split, "frac", frac))
        n_keep = max(1, int(round(len(all_ids) * frac)))
        chosen = sorted(rng.choice(all_ids, size=n_keep, replace=False).tolist())
    else:
        chosen = all_ids
    print(
        f"\n######## {split} noisy-minus-gauss n={len(chosen)}/{len(all_ids)} "
        f"frac={frac} layers={args.layers} gammas={args.gammas} sigmas={args.sigmas} ########",
        flush=True,
    )

    # pair_vecs[rid][sigma][L] = {wk, cf tensors}
    pair_vecs: dict = {}
    src_info = []
    missing = 0
    for rid in chosen:
        t = hs_by_row[rid]
        ex = examples[rid]
        hg = h480[rid]
        by_sigma = {}
        layer_meta = {}
        for sigma in args.sigmas:
            sk = str(sigma)
            if sk not in t["by_sigma"]:
                missing += 1
                continue
            vecs = {}
            for L in args.layers:
                v_wk = _row(t["by_sigma"][sk]["h_wk"], L) - _row(hg, L)
                v_cf = _row(t["by_sigma"][sk]["h_cf"], L) - _row(hg, L)
                vecs[L] = {
                    "wk": torch.from_numpy(v_wk.astype(np.float32)),
                    "cf": torch.from_numpy(v_cf.astype(np.float32)),
                    "norm_wk": float(np.linalg.norm(v_wk)),
                    "norm_cf": float(np.linalg.norm(v_cf)),
                }
            by_sigma[sigma] = vecs
            layer_meta[sk] = {
                str(L): {"norm_wk": vecs[L]["norm_wk"], "norm_cf": vecs[L]["norm_cf"]}
                for L in args.layers
            }
        pair_vecs[rid] = by_sigma
        src_info.append(
            {
                "row_idx": rid,
                "role": t.get("role"),
                "object": ex["object"],
                "wk": ex["wk_answer"],
                "cf": ex["cf_answer"],
                "sigmas": layer_meta,
            }
        )
    (out / "src_pairs.json").write_text(json.dumps(src_info, indent=2))
    if missing:
        print(f"WARN missing sigma entries: {missing}", flush=True)

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"noisy_v|L{L}|g{g:g}", "layer": L, "gamma": g})

    jsonl = out / "pair_results.jsonl"
    done = load_done(jsonl)
    n_jobs = len(chosen) * len(args.sigmas) * len(configs)
    print(f"{split}: done={len(done)} left≈{n_jobs - len(done)}", flush=True)
    t0 = time.time()
    n_run = 0

    with jsonl.open("a") as fout:
        for cfg in configs:
            print(f"\n=== {split} :: {cfg['name']} ===", flush=True)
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
                for sigma in args.sigmas:
                    key = (split, cfg["name"], rid, int(sigma))
                    if key in done:
                        continue
                    if sigma not in pair_vecs[rid]:
                        continue
                    img_wk, img_cf = add_shared_noise(
                        orig, cfimg, sigma, stable_seed(args.seed, split, rid, sigma, "gauss")
                    )
                    L = cfg["layer"]
                    g = cfg["gamma"]
                    hooks = []
                    try:
                        if L is not None:
                            h = MeanAddHook(pair_vecs[rid][sigma][L]["wk"], g)
                            h.attach(layer_modules[L - 1])
                            hooks.append(h)
                        sc_wk = score_answers(
                            model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                        )
                    finally:
                        for h in hooks:
                            h.detach()
                        hooks.clear()
                    try:
                        if L is not None:
                            h = MeanAddHook(pair_vecs[rid][sigma][L]["cf"], g)
                            h.attach(layer_modules[L - 1])
                            hooks.append(h)
                        sc_cf = score_answers(
                            model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                        )
                    finally:
                        for h in hooks:
                            h.detach()
                    rec = {
                        "split": split,
                        "config": cfg["name"],
                        "layer": L,
                        "gamma": g,
                        "row_idx": rid,
                        "role": hs_by_row[rid].get("role"),
                        "object": ex["object"],
                        "sigma": sigma,
                        "margin_wk": sc_wk["margin"],
                        "margin_cf": sc_cf["margin"],
                        "B": 0.5 * (sc_cf["margin"] + sc_wk["margin"]),
                        "V": 0.5 * (sc_cf["margin"] - sc_wk["margin"]),
                        "wk_ok": bool(sc_wk["margin"] < 0),
                        "cf_ok": bool(sc_cf["margin"] > 0),
                        "vector": "h_noisy(sigma) - h_pureGauss480",
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add(key)
                    n_run += 1
                    if n_run % 25 == 0:
                        elapsed = time.time() - t0
                        rate = n_run / max(elapsed, 1e-6)
                        print(
                            f"  progress {split} {cfg['name']} {j+1}/{len(chosen)} "
                            f"ran={n_run} {rate:.2f} pair-sigma/s",
                            flush=True,
                        )
            summary = summarize(jsonl, out / "summary.json", configs, args.sigmas, split)
            for row in summary:
                if row["config"] != cfg["name"]:
                    continue
                print(
                    f"SUM {split} {row['config']:18s} σ={row['sigma']:3d} n={row['n']:3d} "
                    f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} paired={row['paired']:.3f} "
                    f"V={row['V']:+.3f} B={row['B']:+.3f}",
                    flush=True,
                )
    print(f"DONE {split} -> {out}", flush=True)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument("--layers", nargs="+", type=int, default=[19, 20, 21, 22])
    p.add_argument("--gammas", nargs="+", type=float, default=[1.0, 3.0, 5.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 160, 240, 320])
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--frac", type=float, default=1.0, help="Fraction of pairs to keep (e.g. 0.2)")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(DEFAULT_MODEL),
                "vector": "h_noisy(sigma) - h_pureGauss480 (cached HS; same noise seed as eval)",
                "splits": args.splits,
                "layers": args.layers,
                "gammas": args.gammas,
                "sigmas": args.sigmas,
                "seed": args.seed,
                "max_side": args.max_side,
                "frac": args.frac,
                "hs_dir": str(HS_DIR),
            },
            indent=2,
        )
    )
    n_cfg = 1 + len(args.layers) * len(args.gammas)
    print(
        f"noisy-minus-gauss Qwen2.5 splits={args.splits} layers={args.layers} "
        f"gammas={args.gammas} sigmas={args.sigmas} frac={args.frac} n_cfg={n_cfg}",
        flush=True,
    )
    print("Loading model...", flush=True)
    # claim GPU briefly
    free, total = torch.cuda.mem_get_info(0)
    print(f"cuda mem free={free/2**30:.2f}GiB total={total/2**30:.2f}GiB", flush=True)
    hold = torch.empty((int(8 * 2**30 // 4),), device="cuda", dtype=torch.float32)
    print(f"GPU claimed {hold.numel()*4/2**30:.2f}GiB; holding 8s", flush=True)
    time.sleep(8)
    del hold
    torch.cuda.empty_cache()

    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    print(f"n_transformer_layers={n_layers}", flush=True)
    for L in args.layers:
        if L < 1 or L > n_layers:
            raise RuntimeError(f"layer {L} out of range 1..{n_layers}")

    for split in args.splits:
        run_split(args, split, model, processor, layer_modules)
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
