#!/usr/bin/env python3
"""Qwen2.5-VL-7B VC: v = h_degraded - h_pureGauss480 on blur / resize-pad / crop.

Same method as noisy-minus-gauss, but degradation axes are:
  - gaussian blur (PIL GaussianBlur radius)
  - resize: shrink to 1/n + center-paste on pure-Gauss σ=480 canvas
  - crop: center-crop keep-ratio, then resize back to original size

Vector is extracted live from the degraded WK/CF image and applied on that same image.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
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
OUT = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_degrade_minus_gauss"

PAD_SIGMA = 480.0
DEFAULT_BLUR = [0, 4, 8, 16, 24, 32]
DEFAULT_PAD_NS = [1, 2, 4, 6, 8]
DEFAULT_CROP_KEEPS = [1.0, 0.75, 0.5, 0.35, 0.25]


def apply_gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    if float(radius) <= 0:
        return img.copy()
    return img.filter(ImageFilter.GaussianBlur(radius=float(radius)))


def paste_position(canvas: Image.Image, patch: Image.Image, position: str) -> Image.Image:
    W, H = canvas.size
    w, h = patch.size
    if position == "center":
        x, y = (W - w) // 2, (H - h) // 2
    elif position == "top_left":
        x, y = 0, 0
    elif position == "bottom_right":
        x, y = W - w, H - h
    else:
        raise ValueError(position)
    out = canvas.copy()
    out.paste(patch, (x, y))
    return out


def pure_gauss_canvas(size_wh, sigma: float, seed: int) -> Image.Image:
    w, h = size_wh
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=(h, w, 3)).astype(
        np.float32
    )
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def resize_pad_center(img: Image.Image, n_side: int, sigma: float, seed: int) -> Image.Image:
    W, H = img.size
    tw = max(1, W // int(n_side))
    th = max(1, H // int(n_side))
    small = img.resize((tw, th), Image.Resampling.LANCZOS)
    bg = pure_gauss_canvas((W, H), sigma, seed)
    return paste_position(bg, small, "center")


def center_crop_resize(img: Image.Image, keep: float) -> Image.Image:
    """Keep center fraction `keep`, then resize back to original size."""
    keep = float(keep)
    if keep >= 0.999:
        return img.copy()
    W, H = img.size
    cw = max(1, int(round(W * keep)))
    ch = max(1, int(round(H * keep)))
    x0 = (W - cw) // 2
    y0 = (H - ch) // 2
    cropped = img.crop((x0, y0, x0 + cw, y0 + ch))
    return cropped.resize((W, H), Image.Resampling.LANCZOS)


def make_conditions(blur_radii, pad_ns, crop_keeps):
    conds = []
    for r in blur_radii:
        conds.append({"kind": "blur", "level": float(r), "name": f"blur_r{int(r)}"})
    for n in pad_ns:
        conds.append({"kind": "resize", "level": int(n), "name": f"resize_n{int(n)}"})
    for k in crop_keeps:
        tag = f"{k:g}".replace(".", "p")
        conds.append({"kind": "crop", "level": float(k), "name": f"crop_k{tag}"})
    return conds


def degrade_pair(orig, cfimg, cond, seed: int):
    kind = cond["kind"]
    if kind == "blur":
        r = float(cond["level"])
        return apply_gaussian_blur(orig, r), apply_gaussian_blur(cfimg, r)
    if kind == "resize":
        n = int(cond["level"])
        return (
            resize_pad_center(orig, n, PAD_SIGMA, stable_seed(seed, "wk", "pad")),
            resize_pad_center(cfimg, n, PAD_SIGMA, stable_seed(seed, "cf", "pad")),
        )
    if kind == "crop":
        k = float(cond["level"])
        return center_crop_resize(orig, k), center_crop_resize(cfimg, k)
    raise ValueError(kind)


@torch.no_grad()
def last_hs(model, processor, image, prompt, layers):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out, inputs
    return hs


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["split"], r["config"], int(r["row_idx"]), r["cond"]))
    return done


def summarize(jsonl: Path, splits, configs, conds):
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((r["split"], r["config"], r["cond"]), []).append(r)
    out = {}
    for split in splits:
        out[split] = []
        for cfg in configs:
            for cond in conds:
                rs = by.get((split, cfg["name"], cond["name"]), [])
                if not rs:
                    continue
                out[split].append(
                    {
                        "config": cfg["name"],
                        "cond": cond["name"],
                        "kind": cond["kind"],
                        "level": cond["level"],
                        "n": len(rs),
                        "accWK": float(np.mean([x["wk_ok"] for x in rs])),
                        "accCF": float(np.mean([x["cf_ok"] for x in rs])),
                        "paired": float(np.mean([x["wk_ok"] and x["cf_ok"] for x in rs])),
                        "V": float(np.mean([x["V"] for x in rs])),
                        "B": float(np.mean([x["B"] for x in rs])),
                    }
                )
    return out


def pick_subset(pool, frac: float, seed: int):
    pool = sorted(int(x) for x in pool)
    n = max(1, int(round(len(pool) * frac)))
    n = min(n, len(pool))
    rng = np.random.default_rng(seed)
    chosen = sorted(int(x) for x in rng.choice(pool, size=n, replace=False))
    return chosen


def run_split(args, split, model, processor, layer_modules, configs, conds):
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, split)}
    all_ids = sorted(examples)
    if args.subset_dir is not None:
        src = Path(args.subset_dir) / split / "src_pairs.json"
        rows = json.loads(src.read_text())
        chosen = []
        for x in rows:
            rid = int(x["row_idx"] if isinstance(x, dict) else x)
            if rid in examples:
                chosen.append(rid)
        chosen = sorted(set(chosen))
        print(f"  using subset_dir {src} -> {len(chosen)} ids", flush=True)
    else:
        chosen = pick_subset(
            all_ids, args.frac, stable_seed(args.seed, split, "degrade_frac", args.frac)
        )
    print(
        f"\n######## {split} degrade-minus-gauss n={len(chosen)}/{len(all_ids)} "
        f"conds={len(conds)} layers={args.layers} gammas={args.gammas} ########",
        flush=True,
    )

    # optional cached pure-gauss HS (same prompt family); fall back to live
    g480_path = (
        HERE
        / "unclear_experiments_qwen2.5"
        / f"visual_counterfact_{split}_tsne_L15_L20_gauss480"
        / "h_pure_gauss480.pt"
    )
    h480_cache = {}
    if g480_path.exists():
        packed = torch.load(g480_path, map_location="cpu", weights_only=False)
        raw = {int(k): v for k, v in packed["by_row"].items()}
        for rid, hg in raw.items():
            if rid not in examples:
                continue
            # cached as [n_hs, dim] indexed by layer id L (same as hidden_states[L])
            row = {}
            for L in args.layers:
                if torch.is_tensor(hg):
                    t = hg[int(L)]
                elif isinstance(hg, dict):
                    t = hg[L]
                else:
                    t = hg[int(L)]
                if torch.is_tensor(t):
                    row[L] = t.float().cpu().contiguous().view(-1)
                else:
                    row[L] = torch.from_numpy(np.asarray(t, dtype=np.float32).reshape(-1))
            h480_cache[rid] = row
        print(f"  cached h_g480 rows={len(h480_cache)}", flush=True)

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
            if rid in h480_cache and all(L in h480_cache[rid] for L in args.layers):
                h_g = h480_cache[rid]
            else:
                gauss = pure_gauss_canvas(
                    orig.size, PAD_SIGMA, stable_seed(args.seed, split, rid, 480, "pure")
                )
                h_g = last_hs(model, processor, gauss, prompt, args.layers)

            for cond in conds:
                need = [
                    c
                    for c in configs
                    if (split, c["name"], rid, cond["name"]) not in done
                ]
                if not need:
                    continue
                try:
                    img_wk, img_cf = degrade_pair(
                        orig, cfimg, cond, stable_seed(args.seed, split, rid, cond["name"])
                    )
                    hs_wk = last_hs(model, processor, img_wk, prompt, args.layers)
                    hs_cf = last_hs(model, processor, img_cf, prompt, args.layers)
                    vecs = {
                        L: {
                            "wk": (hs_wk[L] - h_g[L]).contiguous(),
                            "cf": (hs_cf[L] - h_g[L]).contiguous(),
                        }
                        for L in args.layers
                    }
                    sc_wk_base = score_answers(
                        model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                    )
                    sc_cf_base = score_answers(
                        model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                    )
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
                                sc_wk = score_answers(
                                    model,
                                    processor,
                                    img_wk,
                                    prompt,
                                    ex["wk_answers"],
                                    ex["cf_answer"],
                                )
                            finally:
                                for hk in hooks:
                                    hk.detach()
                                hooks.clear()
                            try:
                                h = MeanAddHook(vecs[L]["cf"], g)
                                h.attach(layer_modules[L - 1])
                                hooks.append(h)
                                sc_cf = score_answers(
                                    model,
                                    processor,
                                    img_cf,
                                    prompt,
                                    ex["wk_answers"],
                                    ex["cf_answer"],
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
                            "cond": cond["name"],
                            "kind": cond["kind"],
                            "level": cond["level"],
                            "margin_wk": sc_wk["margin"],
                            "margin_cf": sc_cf["margin"],
                            "B": 0.5 * (sc_cf["margin"] + sc_wk["margin"]),
                            "V": 0.5 * (sc_cf["margin"] - sc_wk["margin"]),
                            "wk_ok": bool(sc_wk["margin"] < 0),
                            "cf_ok": bool(sc_cf["margin"] > 0),
                            "vector": "h_degraded - h_pureGauss480",
                        }
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        done.add((split, cfg["name"], rid, cond["name"]))
                        n_run += 1
                except Exception as e:
                    print(
                        f"WARN skip {split} rid={rid} cond={cond['name']}: "
                        f"{type(e).__name__}: {e}",
                        flush=True,
                    )
                    continue
            if (j + 1) % 2 == 0 or (j + 1) == len(chosen):
                elapsed = time.time() - t0
                print(
                    f"  {split} pair {j+1}/{len(chosen)} ran={n_run} "
                    f"{n_run/max(elapsed,1):.2f} cfg/s",
                    flush=True,
                )
    summary = summarize(jsonl, [split], configs, conds)
    for row in summary[split]:
        print(
            f"SUM {split} {row['config']:18s} {row['cond']:12s} n={row['n']:3d} "
            f"accWK={row['accWK']:.3f} accCF={row['accCF']:.3f} paired={row['paired']:.3f}",
            flush=True,
        )
    return summary[split]


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument("--layers", nargs="+", type=int, default=[20, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[5.0])
    p.add_argument("--blur_radii", nargs="+", type=float, default=DEFAULT_BLUR)
    p.add_argument("--pad_ns", nargs="+", type=int, default=DEFAULT_PAD_NS)
    p.add_argument("--crop_keeps", nargs="+", type=float, default=DEFAULT_CROP_KEEPS)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument(
        "--subset_dir",
        type=Path,
        default=None,
        help="If set, use {subset_dir}/{split}/src_pairs.json row ids (e.g. blur_pad_steer25)",
    )
    p.add_argument("--out_dir", type=Path, default=OUT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    conds = make_conditions(args.blur_radii, args.pad_ns, args.crop_keeps)
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"deg_v|L{L}|g{g:g}", "layer": L, "gamma": g})

    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": str(DEFAULT_MODEL),
                "vector": "h_degraded - h_pureGauss480 (live HS on degraded image)",
                "splits": args.splits,
                "layers": args.layers,
                "gammas": args.gammas,
                "blur_radii": args.blur_radii,
                "pad_ns": args.pad_ns,
                "crop_keeps": args.crop_keeps,
                "frac": args.frac,
                "subset_dir": str(args.subset_dir) if args.subset_dir else None,
                "seed": args.seed,
                "conditions": conds,
            },
            indent=2,
        )
    )
    print(
        f"degrade-minus-gauss Qwen2.5 splits={args.splits} layers={args.layers} "
        f"gammas={args.gammas} frac={args.frac} n_cond={len(conds)} n_cfg={len(configs)}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    print(f"n_transformer_layers={n_layers}", flush=True)
    for L in args.layers:
        if L < 1 or L > n_layers:
            raise RuntimeError(f"layer {L} out of range 1..{n_layers}")

    summary = {}
    for split in args.splits:
        summary[split] = run_split(args, split, model, processor, layer_modules, configs, conds)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
