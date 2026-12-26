#!/usr/bin/env python3
"""Image-token steer on Visual-Counterfact color (same 33 frac20 pairs).

Best MCQ recipe: L16, γ=2, MeanAdd on every image token.
Vector (VC-adapted): for eval noise level σ,
  v_i = h(img_σ)_i − h(img_σ + 80)_i
i.e. residual vs +80 Gaussian on top of the already-noisy image
(not h−h_gauss480).

Matched: WK image uses v from WK; CF image uses v from CF.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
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
from run_vlm_robustbench_reason50_img_token_steer_swap import (  # noqa: E402
    ImageTokenMeanAddHook,
    image_token_index,
    prefill_hs_image_tokens,
)
from run_visual_counterfact_lowrank_steer import build_chat_inputs  # noqa: E402

SRC_PAIRS = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_noisy_minus_gauss_frac20_L27_g79"
    / "color"
    / "src_pairs.json"
)
OUT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_img_token_L16_g2_delta80_frac20"
)

LAYER = 16
GAMMA = 2.0
DELTA = 80  # extra noise on top of σ
SIGMAS = [0, 160, 240, 320]
MAX_SIDE = 768
SEED = 0


def add_extra_gauss(img: Image.Image, delta: float, seed: int) -> Image.Image:
    if delta <= 0:
        return img.copy()
    x = np.asarray(img, dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, float(delta), size=x.shape).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def load_done(path: Path) -> set[tuple]:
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


def summarize(jsonl: Path, configs, sigmas) -> list[dict]:
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                by.setdefault((r["config"], int(r["sigma"])), []).append(r)
    rows = []
    for cfg in configs:
        for sigma in sigmas:
            rs = by.get((cfg["name"], sigma), [])
            if not rs:
                continue
            rows.append(
                {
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
    return rows


@torch.no_grad()
def score_with_img_steer(
    model, processor, image, prompt, wk_answers, cf_answer, layer_modules, layer, gamma, vecs, pos
):
    """Attach image-token MeanAdd for the duration of score_answers prefills."""
    if layer is None:
        return score_answers(model, processor, image, prompt, wk_answers, cf_answer)

    # Recompute positions for this image/prompt (same layout expected)
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos_now = image_token_index(model, inputs)
    if pos_now.numel() != vecs.shape[0]:
        raise RuntimeError(f"img token count {pos_now.numel()} != vecs {vecs.shape[0]}")
    pos = pos_now
    del inputs

    hk = ImageTokenMeanAddHook(vecs, gamma, pos)
    try:
        hk.attach(layer_modules[int(layer) - 1])
        return score_answers(model, processor, image, prompt, wk_answers, cf_answer)
    finally:
        hk.detach()


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "color"
    out.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(SRC_PAIRS.read_text())
    chosen = [int(x["row_idx"]) for x in pairs]
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, "color")}

    configs = [
        {"name": "baseline", "layer": None, "gamma": 0.0},
        {
            "name": f"img_tokens|L{LAYER}|g{GAMMA:g}|δ{DELTA}",
            "layer": LAYER,
            "gamma": GAMMA,
        },
    ]

    (OUT / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(DEFAULT_MODEL),
                "dataset_pairs": str(SRC_PAIRS),
                "n_pairs": len(chosen),
                "vector": f"v_i = h(σ)_i - h(σ+{DELTA})_i at image tokens (matched WK/CF)",
                "apply": f"MeanAdd γ={GAMMA} at layer {LAYER} on every image token",
                "best_recipe_from": "mmbench clear_ok_corrupt_fail img_token search → L16 g2",
                "sigmas": SIGMAS,
                "delta": DELTA,
                "max_side": MAX_SIDE,
                "seed": SEED,
            },
            indent=2,
        )
    )

    print(
        f"VC img-token L{LAYER} g{GAMMA} δ={DELTA} n={len(chosen)} sigmas={SIGMAS}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)

    jsonl = out / "pair_results.jsonl"
    done = load_done(jsonl)
    t0 = time.time()
    n_run = 0

    with jsonl.open("a") as fout:
        for cfg in configs:
            print(f"\n=== {cfg['name']} ===", flush=True)
            for j, rid in enumerate(chosen):
                ex = examples[rid]
                prompt = make_prompt(
                    "color", ex["object"], ex["wk_answer"], ex["cf_answer"], rid, SEED
                )
                orig, cfimg = resize_pair(
                    decode_image(ex["original_image"]),
                    decode_image(ex["counterfact_image"]),
                    MAX_SIDE,
                )
                for sigma in SIGMAS:
                    key = (cfg["name"], rid, int(sigma))
                    if key in done:
                        continue

                    img_wk, img_cf = add_shared_noise(
                        orig, cfimg, sigma, stable_seed(SEED, "color", rid, sigma, "gauss")
                    )

                    L = cfg["layer"]
                    g = cfg["gamma"]
                    vec_wk = vec_cf = pos = None
                    if L is not None:
                        img_wk2 = add_extra_gauss(
                            img_wk, DELTA, stable_seed(SEED, "color", rid, sigma, "δ", "wk")
                        )
                        img_cf2 = add_extra_gauss(
                            img_cf, DELTA, stable_seed(SEED, "color", rid, sigma, "δ", "cf")
                        )
                        hs_wk, pos, _ = prefill_hs_image_tokens(
                            model, processor, img_wk, prompt, [L]
                        )
                        hs_wk2, pos2, _ = prefill_hs_image_tokens(
                            model, processor, img_wk2, prompt, [L]
                        )
                        if pos2.numel() != pos.numel() or not torch.equal(pos2, pos):
                            raise RuntimeError(f"WK img token mismatch rid={rid} σ={sigma}")
                        vec_wk = (hs_wk[L] - hs_wk2[L]).contiguous()
                        del hs_wk, hs_wk2

                        hs_cf, pos_cf, _ = prefill_hs_image_tokens(
                            model, processor, img_cf, prompt, [L]
                        )
                        hs_cf2, pos_cf2, _ = prefill_hs_image_tokens(
                            model, processor, img_cf2, prompt, [L]
                        )
                        if pos_cf2.numel() != pos_cf.numel() or not torch.equal(pos_cf2, pos_cf):
                            raise RuntimeError(f"CF img token mismatch rid={rid} σ={sigma}")
                        vec_cf = (hs_cf[L] - hs_cf2[L]).contiguous()
                        # WK/CF images same size → same n_img tokens; positions may match
                        pos = pos_cf
                        del hs_cf, hs_cf2

                    sc_wk = score_with_img_steer(
                        model,
                        processor,
                        img_wk,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        layer_modules,
                        L,
                        g,
                        vec_wk,
                        pos,
                    )
                    sc_cf = score_with_img_steer(
                        model,
                        processor,
                        img_cf,
                        prompt,
                        ex["wk_answers"],
                        ex["cf_answer"],
                        layer_modules,
                        L,
                        g,
                        vec_cf,
                        pos,
                    )

                    rec = {
                        "split": "color",
                        "config": cfg["name"],
                        "layer": L,
                        "gamma": g,
                        "delta": DELTA if L is not None else None,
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
                        "vector": f"h(σ)_imgTok - h(σ+{DELTA})_imgTok",
                        "n_img_tokens": int(pos.numel()) if pos is not None else None,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add(key)
                    n_run += 1
                    if n_run % 10 == 0:
                        elapsed = time.time() - t0
                        print(
                            f"  progress {cfg['name']} {j+1}/{len(chosen)} "
                            f"ran={n_run} {n_run/max(elapsed,1e-6):.2f} pair-σ/s",
                            flush=True,
                        )

            summary = summarize(jsonl, configs, SIGMAS)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            for row in summary:
                if row["config"] != cfg["name"]:
                    continue
                print(
                    f"SUM {row['config']:32s} σ={row['sigma']:3d} n={row['n']:3d} "
                    f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} "
                    f"paired={row['paired']:.3f} V={row['V']:+.3f} B={row['B']:+.3f}",
                    flush=True,
                )

    # delta vs baseline table
    summary = summarize(jsonl, configs, SIGMAS)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    by = {(r["config"], r["sigma"]): r for r in summary}
    print("\n=== Δ vs baseline (accCF) ===", flush=True)
    cmp = []
    for sigma in SIGMAS:
        b = by.get(("baseline", sigma))
        s = by.get((configs[1]["name"], sigma))
        if not (b and s):
            continue
        row = {
            "sigma": sigma,
            "baseline_accCF": b["accCF"],
            "steer_accCF": s["accCF"],
            "delta_accCF": s["accCF"] - b["accCF"],
            "baseline_accWK": b["accWK"],
            "steer_accWK": s["accWK"],
            "delta_accWK": s["accWK"] - b["accWK"],
            "baseline_V": b["V"],
            "steer_V": s["V"],
        }
        cmp.append(row)
        print(
            f"  σ={sigma:3d}: CF {b['accCF']:.3f}→{s['accCF']:.3f} ({row['delta_accCF']:+.3f})  "
            f"WK {b['accWK']:.3f}→{s['accWK']:.3f} ({row['delta_accWK']:+.3f})  "
            f"V {b['V']:+.2f}→{s['V']:+.2f}",
            flush=True,
        )
    (out / "delta_vs_baseline.json").write_text(json.dumps(cmp, indent=2))
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
