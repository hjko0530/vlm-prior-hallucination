#!/usr/bin/env python3
"""Matched vs crossed / null-image probe for noisy−gauss Visual-Counterfact.

Same recipe as visual_counterfact_noisy_minus_gauss_frac20_L27_g79:
  v = h_noisy(σ) − h_pureGauss480, MeanAdd at last token, layer 27, γ∈{7,9}.

Question: is the CF-acc gain real visual enhancement, or answer-color preference?

Tests
-----
1. matched  — current recipe: WK image + v_wk, CF image + v_cf
2. crossed  — swap vectors: WK image + v_cf, CF image + v_wk
   • preference for source-image color word → crossed collapses CF / WK accuracy
   • real image-specific visual help → matched ≫ crossed
3. null_gray — gray image + v_wk / v_cf (no object evidence)
   • preference → v_wk pushes margin toward WK color, v_cf toward CF color
   • visual-only → little structured push toward the pair's colors

Baseline is re-run for the same pairs/sigmas for a clean delta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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
from run_visual_counterfact_noisy_minus_gauss_qwen25 import (  # noqa: E402
    HS_DIR,
    _row,
    load_done,
)

HERE = Path(__file__).resolve().parent
SRC_EXP = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_noisy_minus_gauss_frac20_L27_g79"
)
DEFAULT_OUT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_noisy_minus_gauss_frac20_L27_g79_pref_vs_vision"
)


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
                    "mean_margin_wk": float(np.mean([r["margin_wk"] for r in rs])),
                    "mean_margin_cf": float(np.mean([r["margin_cf"] for r in rs])),
                }
            )
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def summarize_null(jsonl: Path, out_json: Path, gammas, sigmas):
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                by.setdefault((r["which_v"], float(r["gamma"]), int(r["sigma"])), []).append(r)
    rows = []
    for which in ("wk", "cf"):
        for g in gammas:
            for sigma in sigmas:
                rs = by.get((which, float(g), int(sigma)), [])
                if not rs:
                    continue
                rows.append(
                    {
                        "which_v": which,
                        "gamma": g,
                        "sigma": sigma,
                        "n": len(rs),
                        "mean_margin": float(np.mean([r["margin"] for r in rs])),
                        "frac_favor_wk": float(np.mean([r["margin"] < 0 for r in rs])),
                        "frac_favor_cf": float(np.mean([r["margin"] > 0 for r in rs])),
                        "mean_delta_vs_base": float(
                            np.mean([r["margin"] - r["margin_base"] for r in rs])
                        ),
                    }
                )
    out_json.write_text(json.dumps(rows, indent=2))
    return rows


def load_pair_vecs(chosen, examples, h480, layers, sigmas):
    hs_by_row = {}
    for path in sorted(HS_DIR.glob("color__*.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        rid = int(obj["row_idx"])
        if rid in examples and rid in h480:
            hs_by_row[rid] = obj
    pair_vecs = {}
    src_info = []
    for rid in chosen:
        t = hs_by_row[rid]
        ex = examples[rid]
        hg = h480[rid]
        by_sigma = {}
        layer_meta = {}
        for sigma in sigmas:
            sk = str(sigma)
            if sk not in t["by_sigma"]:
                continue
            vecs = {}
            for L in layers:
                v_wk = _row(t["by_sigma"][sk]["h_wk"], L) - _row(hg, L)
                v_cf = _row(t["by_sigma"][sk]["h_cf"], L) - _row(hg, L)
                vecs[L] = {
                    "wk": torch.from_numpy(v_wk.astype(np.float32)),
                    "cf": torch.from_numpy(v_cf.astype(np.float32)),
                    "norm_wk": float(np.linalg.norm(v_wk)),
                    "norm_cf": float(np.linalg.norm(v_cf)),
                    "cos": float(
                        np.dot(v_wk, v_cf)
                        / (np.linalg.norm(v_wk) * np.linalg.norm(v_cf) + 1e-8)
                    ),
                }
            by_sigma[sigma] = vecs
            layer_meta[sk] = {
                str(L): {
                    "norm_wk": vecs[L]["norm_wk"],
                    "norm_cf": vecs[L]["norm_cf"],
                    "cos": vecs[L]["cos"],
                }
                for L in layers
            }
        pair_vecs[rid] = by_sigma
        src_info.append(
            {
                "row_idx": rid,
                "object": ex["object"],
                "wk": ex["wk_answer"],
                "cf": ex["cf_answer"],
                "sigmas": layer_meta,
            }
        )
    return pair_vecs, src_info


def score_pair(model, processor, img_wk, img_cf, prompt, ex, layer_modules, L, g, v_for_wk, v_for_cf):
    hooks = []
    try:
        if L is not None:
            h = MeanAddHook(v_for_wk, g)
            h.attach(layer_modules[L - 1])
            hooks.append(h)
        sc_wk = score_answers(model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"])
    finally:
        for h in hooks:
            h.detach()
        hooks.clear()
    try:
        if L is not None:
            h = MeanAddHook(v_for_cf, g)
            h.attach(layer_modules[L - 1])
            hooks.append(h)
        sc_cf = score_answers(model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"])
    finally:
        for h in hooks:
            h.detach()
    return sc_wk, sc_cf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--layers", nargs="+", type=int, default=[27])
    p.add_argument("--gammas", nargs="+", type=float, default=[7.0, 9.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 160, 240, 320])
    p.add_argument("--null_sigmas", nargs="+", type=int, default=[160, 320])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--skip_matched",
        action="store_true",
        help="Reuse matched/baseline from SRC_EXP pair_results.jsonl",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(DEFAULT_MODEL),
                "source_experiment": str(SRC_EXP),
                "vector": "h_noisy(sigma) - h_pureGauss480",
                "tests": ["baseline", "matched", "crossed", "null_gray"],
                "layers": args.layers,
                "gammas": args.gammas,
                "sigmas": args.sigmas,
                "null_sigmas": args.null_sigmas,
                "frac": args.frac,
                "seed": args.seed,
                "max_side": args.max_side,
            },
            indent=2,
        )
    )

    g480_path = (
        HERE
        / "unclear_experiments_qwen2.5"
        / "visual_counterfact_color_tsne_L15_L20_gauss480"
        / "h_pure_gauss480.pt"
    )
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, "color")}
    packed = torch.load(g480_path, map_location="cpu", weights_only=False)
    h480 = {int(k): v for k, v in packed["by_row"].items()}

    hs_ids = []
    for path in sorted(HS_DIR.glob("color__*.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        rid = int(obj["row_idx"])
        if rid in examples and rid in h480:
            hs_ids.append(rid)
    rng = np.random.default_rng(stable_seed(args.seed, "color", "frac", args.frac))
    n_keep = max(1, int(round(len(hs_ids) * args.frac)))
    chosen = sorted(rng.choice(sorted(hs_ids), size=n_keep, replace=False).tolist())
    # Prefer exact same 33 ids as the source experiment if present
    src_pairs = SRC_EXP / "color" / "src_pairs.json"
    if src_pairs.exists():
        chosen = [int(x["row_idx"]) for x in json.loads(src_pairs.read_text())]
        print(f"using src_pairs n={len(chosen)} from {src_pairs}", flush=True)
    else:
        print(f"frac subsample n={len(chosen)}/{len(hs_ids)}", flush=True)

    pair_vecs, src_info = load_pair_vecs(chosen, examples, h480, args.layers, args.sigmas)
    out = args.out_dir / "color"
    out.mkdir(parents=True, exist_ok=True)
    (out / "src_pairs.json").write_text(json.dumps(src_info, indent=2))

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0, "mode": "baseline"}]
    for L in args.layers:
        for g in args.gammas:
            configs.append(
                {"name": f"matched|L{L}|g{g:g}", "layer": L, "gamma": g, "mode": "matched"}
            )
            configs.append(
                {"name": f"crossed|L{L}|g{g:g}", "layer": L, "gamma": g, "mode": "crossed"}
            )

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)

    jsonl = out / "pair_results.jsonl"
    done = load_done(jsonl)

    # Optionally seed baseline+matched from source experiment
    if args.skip_matched and (SRC_EXP / "color" / "pair_results.jsonl").exists():
        src_done = 0
        with (SRC_EXP / "color" / "pair_results.jsonl").open() as fin, jsonl.open("a") as fout:
            for line in fin:
                r = json.loads(line)
                if r["config"] == "baseline":
                    name = "baseline"
                elif r["config"].startswith("noisy_v|"):
                    # noisy_v|L27|g7 → matched|L27|g7
                    name = "matched|" + r["config"].split("|", 1)[1]
                else:
                    continue
                key = ("color", name, int(r["row_idx"]), int(r["sigma"]))
                if key in done:
                    continue
                r = dict(r)
                r["config"] = name
                r["mode"] = "baseline" if name == "baseline" else "matched"
                r["vector"] = "h_noisy(sigma) - h_pureGauss480"
                fout.write(json.dumps(r) + "\n")
                done.add(key)
                src_done += 1
        print(f"seeded {src_done} baseline/matched rows from source experiment", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for cfg in configs:
            print(f"\n=== color :: {cfg['name']} ===", flush=True)
            for j, rid in enumerate(chosen):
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
                    key = ("color", cfg["name"], rid, int(sigma))
                    if key in done:
                        continue
                    if sigma not in pair_vecs[rid]:
                        continue
                    img_wk, img_cf = add_shared_noise(
                        orig, cfimg, sigma, stable_seed(args.seed, "color", rid, sigma, "gauss")
                    )
                    L = cfg["layer"]
                    g = cfg["gamma"]
                    mode = cfg["mode"]
                    if mode == "baseline":
                        v_wk = v_cf = None
                        sc_wk, sc_cf = score_pair(
                            model, processor, img_wk, img_cf, prompt, ex, layer_modules, None, 0.0, None, None
                        )
                    else:
                        vecs = pair_vecs[rid][sigma][L]
                        if mode == "matched":
                            v_for_wk, v_for_cf = vecs["wk"], vecs["cf"]
                        elif mode == "crossed":
                            v_for_wk, v_for_cf = vecs["cf"], vecs["wk"]
                        else:
                            raise RuntimeError(mode)
                        sc_wk, sc_cf = score_pair(
                            model,
                            processor,
                            img_wk,
                            img_cf,
                            prompt,
                            ex,
                            layer_modules,
                            L,
                            g,
                            v_for_wk,
                            v_for_cf,
                        )
                    rec = {
                        "split": "color",
                        "config": cfg["name"],
                        "mode": mode,
                        "layer": L,
                        "gamma": g,
                        "row_idx": rid,
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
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
                    if n_run % 20 == 0:
                        elapsed = time.time() - t0
                        print(
                            f"  progress {cfg['name']} {j+1}/{len(chosen)} "
                            f"ran={n_run} {n_run/max(elapsed,1e-6):.2f} pair-sigma/s",
                            flush=True,
                        )
            summary = summarize(jsonl, out / "summary.json", configs, args.sigmas, "color")
            for row in summary:
                if row["config"] != cfg["name"]:
                    continue
                print(
                    f"SUM {row['config']:22s} σ={row['sigma']:3d} n={row['n']:3d} "
                    f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} paired={row['paired']:.3f} "
                    f"V={row['V']:+.3f} B={row['B']:+.3f}",
                    flush=True,
                )

    # ---- null gray preference probe ----
    null_jsonl = out / "null_gray_results.jsonl"
    null_done = set()
    if null_jsonl.exists():
        with null_jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                null_done.add((r["row_idx"], r["which_v"], float(r["gamma"]), int(r["sigma"])))

    print("\n=== null_gray preference probe ===", flush=True)
    n_null = 0
    with null_jsonl.open("a") as fout:
        for rid in chosen:
            ex = examples[rid]
            prompt = make_prompt(
                "color", ex["object"], ex["wk_answer"], ex["cf_answer"], rid, args.seed
            )
            orig, _ = resize_pair(
                decode_image(ex["original_image"]),
                decode_image(ex["counterfact_image"]),
                args.max_side,
            )
            gray = Image.new("RGB", orig.size, (128, 128, 128))
            sc_base = score_answers(
                model, processor, gray, prompt, ex["wk_answers"], ex["cf_answer"]
            )
            for sigma in args.null_sigmas:
                if sigma not in pair_vecs[rid]:
                    continue
                for L in args.layers:
                    vecs = pair_vecs[rid][sigma][L]
                    for which, v in (("wk", vecs["wk"]), ("cf", vecs["cf"])):
                        for g in args.gammas:
                            key = (rid, which, float(g), int(sigma))
                            if key in null_done:
                                continue
                            hook = MeanAddHook(v, g)
                            hook.attach(layer_modules[L - 1])
                            try:
                                sc = score_answers(
                                    model,
                                    processor,
                                    gray,
                                    prompt,
                                    ex["wk_answers"],
                                    ex["cf_answer"],
                                )
                            finally:
                                hook.detach()
                            rec = {
                                "row_idx": rid,
                                "object": ex["object"],
                                "wk": ex["wk_answer"],
                                "cf": ex["cf_answer"],
                                "which_v": which,
                                "layer": L,
                                "gamma": g,
                                "sigma": sigma,
                                "margin_base": sc_base["margin"],
                                "margin": sc["margin"],
                                "wk_logprob": sc["wk_logprob"],
                                "cf_logprob": sc["cf_logprob"],
                                "wk_logprob_base": sc_base["wk_logprob"],
                                "cf_logprob_base": sc_base["cf_logprob"],
                            }
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            null_done.add(key)
                            n_null += 1
                            if n_null % 25 == 0:
                                print(f"  null progress ran={n_null}", flush=True)

    null_sum = summarize_null(null_jsonl, out / "null_gray_summary.json", args.gammas, args.null_sigmas)
    for row in null_sum:
        print(
            f"NULL v_{row['which_v']} g={row['gamma']:g} σ={row['sigma']:3d} "
            f"mean_margin={row['mean_margin']:+.3f} Δvs_base={row['mean_delta_vs_base']:+.3f} "
            f"favorWK={row['frac_favor_wk']:.2f} favorCF={row['frac_favor_cf']:.2f}",
            flush=True,
        )

    # ---- paired matched vs crossed deltas ----
    by = {}
    with jsonl.open() as f:
        for line in f:
            r = json.loads(line)
            by[(r["config"], int(r["sigma"]), int(r["row_idx"]))] = r
    cmp_rows = []
    for L in args.layers:
        for g in args.gammas:
            mname = f"matched|L{L}|g{g:g}"
            cname = f"crossed|L{L}|g{g:g}"
            for sigma in args.sigmas:
                ms, cs, bs = [], [], []
                for rid in chosen:
                    m = by.get((mname, sigma, rid))
                    c = by.get((cname, sigma, rid))
                    b = by.get(("baseline", sigma, rid))
                    if not (m and c and b):
                        continue
                    ms.append(m)
                    cs.append(c)
                    bs.append(b)
                if not ms:
                    continue
                cmp_rows.append(
                    {
                        "layer": L,
                        "gamma": g,
                        "sigma": sigma,
                        "n": len(ms),
                        "baseline_accCF": float(np.mean([r["cf_ok"] for r in bs])),
                        "matched_accCF": float(np.mean([r["cf_ok"] for r in ms])),
                        "crossed_accCF": float(np.mean([r["cf_ok"] for r in cs])),
                        "baseline_accWK": float(np.mean([r["wk_ok"] for r in bs])),
                        "matched_accWK": float(np.mean([r["wk_ok"] for r in ms])),
                        "crossed_accWK": float(np.mean([r["wk_ok"] for r in cs])),
                        "matched_minus_base_CF": float(
                            np.mean([m["cf_ok"] for m in ms]) - np.mean([b["cf_ok"] for b in bs])
                        ),
                        "crossed_minus_base_CF": float(
                            np.mean([c["cf_ok"] for c in cs]) - np.mean([b["cf_ok"] for b in bs])
                        ),
                        "matched_minus_crossed_CF": float(
                            np.mean([m["cf_ok"] for m in ms]) - np.mean([c["cf_ok"] for c in cs])
                        ),
                        "mean_cos_vwk_vcf": float(
                            np.mean(
                                [
                                    pair_vecs[rid][sigma][L]["cos"]
                                    for rid in chosen
                                    if sigma in pair_vecs[rid]
                                ]
                            )
                        ),
                    }
                )
    (out / "matched_vs_crossed.json").write_text(json.dumps(cmp_rows, indent=2))
    print("\n=== matched vs crossed (verdict table) ===", flush=True)
    for row in cmp_rows:
        print(
            f"L{row['layer']} g={row['gamma']:g} σ={row['sigma']:3d}: "
            f"accCF base={row['baseline_accCF']:.3f} matched={row['matched_accCF']:.3f} "
            f"crossed={row['crossed_accCF']:.3f}  "
            f"Δm={row['matched_minus_base_CF']:+.3f} Δx={row['crossed_minus_base_CF']:+.3f} "
            f"matched−crossed={row['matched_minus_crossed_CF']:+.3f}  "
            f"cos(v_wk,v_cf)={row['mean_cos_vwk_vcf']:.3f}",
            flush=True,
        )
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
