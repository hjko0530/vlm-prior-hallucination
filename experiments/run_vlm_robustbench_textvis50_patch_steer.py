#!/usr/bin/env python3
"""Patch steering on Text+Visual MMBench, evaluated on VRB-corrupted images.

Protocol:
  1) Apply VLM-RobustBench corruption to clean → corrupted
  2) Add random square patches on corrupted → corrupt+patches
  3) Decode ON corrupted (never on corrupt+patches except for HS)
  4) v = h(corrupt) - h(corrupt+patches)
     Optional later: v = h(corrupt) - mean_k[h(corrupt+patches_k)] for K random patch lays
     (same patch_size/area_frac, different seeds) — flag --n_patch_seeds > 1

Hyperparams: patch_size, area_frac (n_patches = ceil(area*H*W/ps^2)).

Modes:
  pilot  — free-decode, one (ps, area), few layers/gammas, noise augs @ sev=3
  search — letter grid over ps × area × layer × gamma, then free-verify top-K
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

TEXT_CATS = {"ocr", "structuralized_imagetext_understanding"}
REASONING_CATS = {
    "function_reasoning",
    "future_prediction",
    "identity_reasoning",
    "physical_property_reasoning",
}
NOISE_AUGS = ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"]
OUT_ROOT = Path(str(HERE.parent / "outputs" / "vlm_robustbench"))


def bucket_of(category: str) -> str:
    if category in TEXT_CATS:
        return "text"
    if category in REASONING_CATS:
        return "reasoning"
    return "visual_grounding"


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def add_random_patches(
    img: Image.Image,
    patch_size: int,
    area_frac: float,
    seed: int,
    fill: str = "black",
) -> Image.Image:
    im = img.convert("RGB")
    x = np.asarray(im, dtype=np.uint8).copy()
    h, w = x.shape[:2]
    ps = int(max(1, min(patch_size, h, w)))
    area_frac = float(np.clip(area_frac, 0.0, 1.0))
    n_patches = int(np.ceil(area_frac * h * w / max(ps * ps, 1)))
    n_patches = max(1, n_patches) if area_frac > 0 else 0
    rng = np.random.default_rng(int(seed))
    if fill == "mean":
        color = tuple(int(v) for v in x.reshape(-1, 3).mean(axis=0))
    elif fill == "gray":
        color = (128, 128, 128)
    else:
        color = (0, 0, 0)
    for _ in range(n_patches):
        y0 = int(rng.integers(0, max(1, h - ps + 1)))
        x0 = int(rng.integers(0, max(1, w - ps + 1)))
        if fill == "noise":
            x[y0 : y0 + ps, x0 : x0 + ps] = rng.integers(0, 256, size=(ps, ps, 3), dtype=np.uint8)
        elif fill == "random":
            x[y0 : y0 + ps, x0 : x0 + ps] = tuple(int(c) for c in rng.integers(0, 256, size=3))
        else:
            x[y0 : y0 + ps, x0 : x0 + ps] = color
    return Image.fromarray(x, "RGB")


def mean_hs(hs_list, layers):
    out = {}
    for L in layers:
        out[L] = torch.stack([h[L] for h in hs_list], dim=0).mean(dim=0).contiguous()
    return out


def hs_corrupt_plus_patches(
    model, processor, corrupt, prompt, layers, ps, af, seed_base_args, fill, n_seeds
):
    """Prefill corrupt+patches; if n_seeds>1 average HS over independent patch lays."""
    hs_list = []
    preview_img = None
    seed0, tag, mm_idx, aug_name, severity = seed_base_args
    for k in range(max(1, int(n_seeds))):
        seed_p = stable_seed(seed0, tag, mm_idx, aug_name, severity, ps, int(af * 1000), k)
        corrupt_p = add_random_patches(corrupt, ps, af, seed_p, fill=fill)
        if preview_img is None:
            preview_img = corrupt_p
        _, hs = prefill(model, processor, corrupt_p, prompt, True, layers)
        hs_list.append(hs)
    return (mean_hs(hs_list, layers) if len(hs_list) > 1 else hs_list[0]), preview_img


def select_text_visual_idxs(dataset, n: int, sample_seed: int):
    pool = []
    for i, row in enumerate(dataset):
        b = bucket_of(row["category"])
        if b in ("text", "visual_grounding"):
            pool.append((i, b))
    if len(pool) < n:
        raise SystemExit(f"Only {len(pool)} text/visual items, need {n}")
    rng = np.random.default_rng(sample_seed)
    by_bucket = defaultdict(list)
    for i, b in pool:
        by_bucket[b].append(i)
    n_text_pool = len(by_bucket["text"])
    n_vis_pool = len(by_bucket["visual_grounding"])
    n_text = max(8, int(round(n * n_text_pool / (n_text_pool + n_vis_pool))))
    n_text = min(n_text, n_text_pool, n - 1)
    n_vis = min(n - n_text, n_vis_pool)
    idxs = []
    idxs.extend(rng.choice(by_bucket["text"], size=n_text, replace=False).tolist())
    idxs.extend(rng.choice(by_bucket["visual_grounding"], size=n_vis, replace=False).tolist())
    idxs = sorted(set(int(i) for i in idxs))
    while len(idxs) < n:
        extra = [i for i, _ in pool if i not in idxs]
        idxs.append(int(rng.choice(extra)))
        idxs = sorted(set(idxs))
    return idxs[:n]


def select_balanced_per_category(dataset, per_cat: int, sample_seed: int):
    """Pick `per_cat` samples from each text+visual fine category (excl reasoning)."""
    by_cat = defaultdict(list)
    for i, row in enumerate(dataset):
        cat = row["category"]
        if bucket_of(cat) in ("text", "visual_grounding"):
            by_cat[cat].append(i)
    rng = np.random.default_rng(sample_seed)
    idxs = []
    for cat in sorted(by_cat.keys()):
        members = by_cat[cat]
        k = min(per_cat, len(members))
        if k < per_cat:
            print(f"WARN: category {cat} only has {len(members)} < {per_cat}", flush=True)
        idxs.extend(rng.choice(members, size=k, replace=False).tolist())
    return sorted(set(int(i) for i in idxs))


@torch.no_grad()
def prefill(model, processor, image, prompt, need_hs: bool, layers):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=need_hs, use_cache=False)
    logits = out.logits[0, -1].float().cpu()
    hs = None
    if need_hs:
        hs = {
            int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
            for L in layers
        }
    del out
    return logits, hs


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=16) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def letter_forms(tokenizer, letter: str):
    forms, seen = [], set()
    for c in [letter, f" {letter}", f"{letter}.", f" {letter}."]:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if ids and ids[0] not in seen:
            seen.add(ids[0])
            forms.append(ids[0])
    return forms


def pred_from_logits(logits, tokenizer, options):
    lp = F.log_softmax(logits.float(), dim=-1)
    letters = [k for k in "ABCD" if k in options]
    best = {
        L: float(max(lp[i].item() for i in letter_forms(tokenizer, L))) for L in letters
    }
    pred = max(best, key=best.get) if best else ""
    return {"pred": pred}


def summarize_paired(rows):
    """Deltas vs matched baseline for same (aug, severity, ps, area)."""
    by = defaultdict(list)
    for r in rows:
        key = (r["aug"], r["severity"], r["patch_size"], r["area_frac"])
        by[key].append(r)
    deltas = []
    overall_by_cfg = defaultdict(list)
    by_bucket = defaultdict(lambda: defaultdict(list))
    for key, rs in by.items():
        aug, sev, ps, af = key
        base_name = f"baseline|ps{ps}|a{af:g}"
        base_rs = [r for r in rs if r["config"] == base_name]
        if not base_rs:
            continue
        base_acc = float(np.mean([r["correct"] for r in base_rs]))
        base_corr = int(sum(r["correct"] for r in base_rs))
        for r in base_rs:
            overall_by_cfg[base_name].append(r["correct"])
            by_bucket[r["bucket"]][base_name].append(r["correct"])
        by_cfg = defaultdict(list)
        for r in rs:
            if r["config"] == base_name:
                continue
            by_cfg[r["config"]].append(r)
        for cfg, crs in by_cfg.items():
            acc = float(np.mean([r["correct"] for r in crs]))
            for r in crs:
                overall_by_cfg[cfg].append(r["correct"])
                by_bucket[r["bucket"]][cfg].append(r["correct"])
            deltas.append(
                {
                    "config": cfg,
                    "aug": aug,
                    "severity": sev,
                    "patch_size": ps,
                    "area_frac": af,
                    "baseline_acc": round(base_acc, 4),
                    "steered_acc": round(acc, 4),
                    "delta_acc": round(acc - base_acc, 4),
                    "correct_delta": int(sum(r["correct"] for r in crs)) - base_corr,
                    "n": len(crs),
                }
            )
    # aggregate across augs for same steer config
    agg = defaultdict(list)
    for d in deltas:
        # strip aug from aggregation key = config name already unique per ps/area/L/g
        agg[d["config"]].append(d)
    agg_list = []
    for cfg, items in agg.items():
        # weighted by n
        n = sum(i["n"] for i in items)
        base_correct = sum(i["baseline_acc"] * i["n"] for i in items)
        steer_correct = sum(i["steered_acc"] * i["n"] for i in items)
        base_acc = base_correct / n
        steer_acc = steer_correct / n
        agg_list.append(
            {
                "config": cfg,
                "patch_size": items[0]["patch_size"],
                "area_frac": items[0]["area_frac"],
                "baseline_acc": round(base_acc, 4),
                "steered_acc": round(steer_acc, 4),
                "delta_acc": round(steer_acc - base_acc, 4),
                "n": n,
                "n_aug_settings": len(items),
            }
        )
    agg_list.sort(key=lambda d: (-d["delta_acc"], -d["steered_acc"]))

    overall = {}
    for cfg, corrects in overall_by_cfg.items():
        overall[cfg] = {
            "n": len(corrects),
            "acc": round(float(np.mean(corrects)), 4),
            "correct": int(sum(corrects)),
        }
    bucket_sum = {}
    for b, cfgs in by_bucket.items():
        bucket_sum[b] = {
            cfg: {"n": len(v), "acc": round(float(np.mean(v)), 4)} for cfg, v in cfgs.items()
        }
    return {
        "overall": overall,
        "ranked_agg": agg_list,
        "ranked_per_aug": sorted(deltas, key=lambda d: (-d["delta_acc"], -d["steered_acc"])),
        "by_bucket": bucket_sum,
        "best": agg_list[0] if agg_list else None,
    }


def save_preview(out_dir, clear, corrupt, corrupt_p, meta, aug, ps, af):
    prev = out_dir / "patch_preview_on_corrupt"
    prev.mkdir(parents=True, exist_ok=True)

    def fit(im, mw=280):
        r = mw / im.width
        return im.resize((mw, max(1, int(im.height * r))), Image.Resampling.LANCZOS)

    panels = [fit(clear), fit(corrupt), fit(corrupt_p)]
    labs = ["clear", f"corrupt:{aug}", f"+patches ps={ps} a={af}"]
    w = sum(p.width for p in panels)
    canvas = Image.new("RGB", (w, max(p.height for p in panels) + 48), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    d.text((4, 4), f"idx{meta['index']} [{meta['bucket']}] {meta['category']}", fill=(0, 0, 0))
    x = 0
    for im, lab in zip(panels, labs):
        canvas.paste(im, (x, 48))
        d.text((x + 4, 26), lab, fill=(20, 20, 20))
        x += im.width
    canvas.save(prev / f"idx{meta['index']}_{meta['bucket']}_{aug}_ps{ps}_a{af}.png")


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "search"], default="pilot")
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--n", type=int, default=50)
    p.add_argument(
        "--per_category",
        type=int,
        default=0,
        help="If >0, sample this many from EACH text+visual fine category (balanced).",
    )
    p.add_argument("--sample_seed", type=int, default=13)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--fill", type=str, default="black")
    p.add_argument("--patch_sizes", nargs="+", type=int, default=[32, 48, 64])
    p.add_argument("--area_fracs", nargs="+", type=float, default=[0.08, 0.15, 0.25])
    p.add_argument("--layers", nargs="+", type=int, default=[24, 26, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.75, 1.0, 1.5, 2.0])
    p.add_argument("--pilot_patch_size", type=int, default=48)
    p.add_argument("--pilot_area_frac", type=float, default=0.15)
    p.add_argument("--verify_topk", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument(
        "--n_patch_seeds",
        type=int,
        default=1,
        help="If >1, average HS over this many independent patch lays: "
        "v = h(corrupt) - mean_k h(corrupt+patches_k). Try 5 later.",
    )
    args = p.parse_args()

    if args.out_dir is None:
        tag = "pilot" if args.mode == "pilot" else "search"
        args.out_dir = OUT_ROOT / f"qwen25_mmbench_textvis50_corrupt_m_patch_{tag}"

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "pilot":
        sizes = [args.pilot_patch_size]
        areas = [args.pilot_area_frac]
        layers = [26, 27]
        gammas = [1.0, 1.5, 2.0]
    else:
        sizes, areas, layers, gammas = args.patch_sizes, args.area_fracs, args.layers, args.gammas

    steer_cfgs = []
    for ps in sizes:
        for af in areas:
            for L in layers:
                for g in gammas:
                    steer_cfgs.append(
                        {
                            "name": f"corrupt_m_patch|L{L}|g{g:g}|ps{ps}|a{af:g}",
                            "layer": L,
                            "gamma": float(g),
                            "patch_size": int(ps),
                            "area_frac": float(af),
                        }
                    )

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    if args.per_category and args.per_category > 0:
        idxs = select_balanced_per_category(dataset, args.per_category, args.sample_seed)
    else:
        idxs = select_text_visual_idxs(dataset, args.n, args.sample_seed)
    sample_meta = [
        {
            "ds_i": i,
            "index": int(dataset[i]["index"]),
            "category": dataset[i]["category"],
            "l2": dataset[i]["L2-category"],
            "bucket": bucket_of(dataset[i]["category"]),
        }
        for i in idxs
    ]
    dump(args.out_dir / "sample_ids.json", sample_meta)
    print(
        f"n={len(idxs)} buckets={dict(Counter(m['bucket'] for m in sample_meta))} "
        f"augs={args.augs} sev={args.severity}",
        flush=True,
    )
    print(
        f"mode={args.mode} steer_cfgs={len(steer_cfgs)} "
        f"vector=h(corrupt)-h(corrupt+patches) decode=ON corrupt",
        flush=True,
    )

    dump(
        args.out_dir / "run_config.json",
        {
            "mode": args.mode,
            "protocol": [
                "1. VRB-corrupt the clean image",
                "2. Add random patches on corrupted",
                "3. Prefill HS on corrupt and corrupt+patches",
                "4. v = h(corrupt) - h(corrupt+patches)",
                "5. Free-decode / letter-score ON corrupted with MeanAddHook",
            ],
            "selection": {
                "text": sorted(TEXT_CATS),
                "excluded_reasoning": sorted(REASONING_CATS),
                "n": len(idxs),
                "per_category": args.per_category or None,
                "sample_seed": args.sample_seed,
                "bucket_counts": dict(Counter(m["bucket"] for m in sample_meta)),
                "category_counts": dict(Counter(m["category"] for m in sample_meta)),
            },
            "vrb": {"augs": args.augs, "severity": args.severity, "aug_seed": args.aug_seed},
            "patch": {
                "fill": args.fill,
                "sizes": sizes,
                "area_fracs": areas,
                "n_patch_seeds": args.n_patch_seeds,
                "placement": "n=ceil(area*H*W/ps^2) random squares on CORRUPTED image",
                "vector": (
                    "h(corrupt)-h(corrupt+patches)"
                    if args.n_patch_seeds <= 1
                    else f"h(corrupt)-mean_k[h(corrupt+patches_k)] k={args.n_patch_seeds}"
                ),
            },
            "layers": layers,
            "gammas": gammas,
            "n_steer_configs": len(steer_cfgs),
            "note": "Previous clear_m_patched pilot was WRONG (tested on patched-only, not VRB-corrupt).",
        },
    )

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    tok = processor.tokenizer
    layer_modules = get_layers(model)
    all_layers = sorted({c["layer"] for c in steer_cfgs})

    jsonl = args.out_dir / (
        "pair_results.jsonl" if args.mode == "pilot" else "pair_results_letter.jsonl"
    )
    done = set()
    rows = []
    if jsonl.exists():
        for line in jsonl.open():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            done.add((r["aug"], int(r["index"]), r["config"]))

    t0 = time.time()
    n_run = 0
    preview_budget = 12

    with jsonl.open("a") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            cat = data["category"]
            l2 = data["L2-category"]
            bucket = bucket_of(cat)
            meta = {"index": mm_idx, "bucket": bucket, "category": cat}

            need_any = any(
                (aug, mm_idx, c["name"]) not in done
                or (aug, mm_idx, f"baseline|ps{c['patch_size']}|a{c['area_frac']:g}") not in done
                for aug in args.augs
                for c in steer_cfgs
            )
            if not need_any:
                continue

            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            clean = (
                Image.open(clean).convert("RGB")
                if not isinstance(clean, Image.Image)
                else clean.convert("RGB")
            )
            clean = resize_max(clean, args.max_side)
            answer = str(data["answer"]).strip().upper()
            options = {
                L: data[L]
                for L in "ABCD"
                if data.get(L) and str(data.get(L)).lower() not in ("nan", "none", "")
            }

            for aug_name in args.augs:
                params = vr_aug.get_aug_params(aug_name, args.severity)
                corrupt = make_augmenter(aug_name, params, args.aug_seed)([clean], j)[0]
                _, hs_n = prefill(model, processor, corrupt, prompt, True, all_layers)

                patch_keys = sorted({(c["patch_size"], c["area_frac"]) for c in steer_cfgs})
                for ps, af in patch_keys:
                    base_name = f"baseline|ps{ps}|a{af:g}"
                    local = []
                    if (aug_name, mm_idx, base_name) not in done:
                        local.append(
                            {
                                "name": base_name,
                                "layer": None,
                                "gamma": 0.0,
                                "patch_size": ps,
                                "area_frac": af,
                                "recipe": None,
                            }
                        )
                    for c in steer_cfgs:
                        if c["patch_size"] == ps and abs(c["area_frac"] - af) < 1e-9:
                            if (aug_name, mm_idx, c["name"]) not in done:
                                local.append({**c, "recipe": "corrupt_m_patch"})
                    if not local:
                        continue

                    seed_args = (
                        args.seed,
                        "patchOnCorrupt",
                        mm_idx,
                        aug_name,
                        args.severity,
                    )
                    hs_np, corrupt_p = hs_corrupt_plus_patches(
                        model,
                        processor,
                        corrupt,
                        prompt,
                        all_layers,
                        ps,
                        af,
                        seed_args,
                        args.fill,
                        args.n_patch_seeds,
                    )
                    if preview_budget > 0:
                        save_preview(
                            args.out_dir, clean, corrupt, corrupt_p, meta, aug_name, ps, af
                        )
                        preview_budget -= 1

                    vecs = {L: (hs_n[L] - hs_np[L]).contiguous() for L in all_layers}

                    for cfg in local:
                        if cfg["recipe"] is None:
                            if args.mode == "pilot":
                                text = free_decode(
                                    model, processor, corrupt, prompt, args.max_new_tokens
                                )
                                pred = extract_answer_letter(text)
                                correct = bool(pred) and pred == answer
                                response = text
                            else:
                                logits, _ = prefill(
                                    model, processor, corrupt, prompt, False, all_layers
                                )
                                sc = pred_from_logits(logits, tok, options)
                                pred, correct = sc["pred"], sc["pred"] == answer
                                response = None
                        else:
                            hooks = []
                            try:
                                hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                hooks.append(hk)
                                if args.mode == "pilot":
                                    text = free_decode(
                                        model, processor, corrupt, prompt, args.max_new_tokens
                                    )
                                    pred = extract_answer_letter(text)
                                    correct = bool(pred) and pred == answer
                                    response = text
                                else:
                                    logits, _ = prefill(
                                        model, processor, corrupt, prompt, False, all_layers
                                    )
                                    sc = pred_from_logits(logits, tok, options)
                                    pred, correct = sc["pred"], sc["pred"] == answer
                                    response = None
                            finally:
                                for h in hooks:
                                    h.detach()

                        rec = {
                            "sample_i": j,
                            "index": mm_idx,
                            "aug": aug_name,
                            "severity": args.severity,
                            "category": cat,
                            "l2": l2,
                            "bucket": bucket,
                            "config": cfg["name"],
                            "recipe": cfg.get("recipe"),
                            "layer": cfg["layer"],
                            "gamma": cfg["gamma"],
                            "patch_size": cfg["patch_size"],
                            "area_frac": cfg["area_frac"],
                            "vector": "h(corrupt)-h(corrupt+patches)",
                            "inference_image": "corrupt",
                            "answer": answer,
                            "pred": pred,
                            "correct": correct,
                        }
                        if response is not None:
                            rec["response"] = response
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        rows.append(rec)
                        done.add((aug_name, mm_idx, cfg["name"]))
                        n_run += 1

                    del hs_np
                del hs_n
                torch.cuda.empty_cache()

            if (j + 1) % 5 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                summary = summarize_paired(rows)
                dump(args.out_dir / "summary.json", summary)

    summary = summarize_paired(rows)
    dump(args.out_dir / "summary.json", summary)
    dump(args.out_dir / "ranked_agg.json", summary["ranked_agg"])
    dump(args.out_dir / "best.json", summary["best"])

    print("\n=== TOP AGG (across noise augs) vs matched baseline ===", flush=True)
    for d in summary["ranked_agg"][:15]:
        print(
            f"  {d['delta_acc']:+.4f}  acc={d['steered_acc']:.4f}  "
            f"base={d['baseline_acc']:.4f}  n={d['n']}  {d['config']}",
            flush=True,
        )

    # Free-decode verify for search
    if args.mode == "search" and summary["ranked_agg"]:
        topk = summary["ranked_agg"][: args.verify_topk]
        topk_names = [d["config"] for d in topk]
        print(f"\n=== FREE-DECODE VERIFY top{len(topk_names)} ===", flush=True)
        # map name -> cfg
        name2cfg = {c["name"]: c for c in steer_cfgs}
        vjsonl = args.out_dir / "pair_results_verify_free.jsonl"
        vrows = []
        with vjsonl.open("w") as fout:
            for j, di in enumerate(idxs):
                data = dataset[int(di)]
                mm_idx = int(data["index"])
                cat = data["category"]
                bucket = bucket_of(cat)
                prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
                clean = images[0]
                clean = (
                    Image.open(clean).convert("RGB")
                    if not isinstance(clean, Image.Image)
                    else clean.convert("RGB")
                )
                clean = resize_max(clean, args.max_side)
                answer = str(data["answer"]).strip().upper()

                for aug_name in args.augs:
                    params = vr_aug.get_aug_params(aug_name, args.severity)
                    corrupt = make_augmenter(aug_name, params, args.aug_seed)([clean], j)[0]
                    _, hs_n = prefill(model, processor, corrupt, prompt, True, all_layers)

                    needed_pa = sorted(
                        {
                            (name2cfg[n]["patch_size"], name2cfg[n]["area_frac"])
                            for n in topk_names
                        }
                    )
                    cache = {}
                    for ps, af in needed_pa:
                        seed_args = (
                            args.seed,
                            "patchOnCorrupt",
                            mm_idx,
                            aug_name,
                            args.severity,
                        )
                        hs_np, _ = hs_corrupt_plus_patches(
                            model,
                            processor,
                            corrupt,
                            prompt,
                            all_layers,
                            ps,
                            af,
                            seed_args,
                            args.fill,
                            args.n_patch_seeds,
                        )
                        cache[(ps, af)] = {
                            L: (hs_n[L] - hs_np[L]).contiguous() for L in all_layers
                        }

                    verify_cfgs = []
                    for ps, af in needed_pa:
                        verify_cfgs.append(
                            {
                                "name": f"baseline|ps{ps}|a{af:g}",
                                "layer": None,
                                "gamma": 0.0,
                                "patch_size": ps,
                                "area_frac": af,
                                "recipe": None,
                            }
                        )
                    for n in topk_names:
                        verify_cfgs.append({**name2cfg[n], "recipe": "corrupt_m_patch"})

                    for cfg in verify_cfgs:
                        ps, af = cfg["patch_size"], cfg["area_frac"]
                        if cfg["recipe"] is None:
                            text = free_decode(
                                model, processor, corrupt, prompt, args.max_new_tokens
                            )
                        else:
                            vecs = cache[(ps, af)]
                            hooks = []
                            try:
                                hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                hooks.append(hk)
                                text = free_decode(
                                    model, processor, corrupt, prompt, args.max_new_tokens
                                )
                            finally:
                                for h in hooks:
                                    h.detach()
                        pred = extract_answer_letter(text)
                        rec = {
                            "index": mm_idx,
                            "aug": aug_name,
                            "severity": args.severity,
                            "bucket": bucket,
                            "category": cat,
                            "config": cfg["name"],
                            "patch_size": ps,
                            "area_frac": af,
                            "answer": answer,
                            "pred": pred,
                            "correct": bool(pred) and pred == answer,
                            "response": text,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        vrows.append(rec)
                if (j + 1) % 10 == 0:
                    print(f"  verify {j+1}/{len(idxs)}", flush=True)
                torch.cuda.empty_cache()

        vsum = summarize_paired(vrows)
        dump(args.out_dir / "summary_verify_free.json", vsum)
        dump(args.out_dir / "ranked_verify_free.json", vsum["ranked_agg"])
        print("VERIFY TOP:", flush=True)
        for d in vsum["ranked_agg"]:
            print(
                f"  {d['delta_acc']:+.4f}  acc={d['steered_acc']:.4f}  "
                f"base={d['baseline_acc']:.4f}  {d['config']}",
                flush=True,
            )

    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
