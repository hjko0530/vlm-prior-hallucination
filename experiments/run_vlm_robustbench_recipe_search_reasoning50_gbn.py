#!/usr/bin/env python3
"""Recipe search on reasoning50: replace white Gaussian σ with Gaussian Blue Noise (GBN).

Extra noise for vector construction is spectral blue noise: white Gaussian filtered
in Fourier domain by radial weight |f|^β (DC=0), then rescaled to pixel std=σ.
Same sample set as white-noise reasoning50 search when --sample_ids is set.

Recipes (ON VLM-RobustBench corrupted image):
  clear_m_noisy   : h(clear)-h(noisy)
  clear_m_noisyσ  : h(clear)-h(noisy+GBN_σ)
  noisy_m_noisyσ  : h(noisy)-h(noisy+GBN_σ)   [main]
  noisy_m_pureσ   : h(noisy)-h(pure_GBN_σ)

Scoring: letter logprob; free-decode verify top-K.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from PIL import Image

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

NOISE_AUGS = ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"]
REASONING_CATS = {
    "function_reasoning",
    "physical_property_reasoning",
    "identity_reasoning",
    "future_prediction",
}
REASONING_L2 = {"attribute_reasoning", "relation_reasoning"}
SIGMA_RECIPES = {"clear_m_noisyσ", "noisy_m_noisyσ", "noisy_m_pureσ"}
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_recipe_search_reasoning50_gbn"
)
SAMPLE_IDS_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_recipe_search_reasoning50_noisy_m_noisyσ"
    / "sample_ids.json"
)


def is_reasoning(row) -> bool:
    return row["category"] in REASONING_CATS or row["L2-category"] in REASONING_L2


def gaussian_blue_noise_field(
    h: int, w: int, channels: int, sigma: float, seed: int, beta: float = 1.0
) -> np.ndarray:
    """Spectral Gaussian blue noise with spatial std = sigma.

    Per channel: FFT of white N(0,1) × |f|^beta (DC zeroed) → IFFT → rescale.
    β=1 is classic blue (power ∝ frequency); higher β is more high-frequency.
    """
    rng = np.random.default_rng(int(seed))
    out = np.empty((h, w, channels), dtype=np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    freq = np.sqrt(fx * fx + fy * fy).astype(np.float32)
    weight = np.power(freq, float(beta), dtype=np.float32)
    weight[0, 0] = 0.0
    for c in range(channels):
        white = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        F = np.fft.rfft2(white) * weight
        blue = np.fft.irfft2(F, s=(h, w)).astype(np.float32)
        std = float(blue.std())
        if std < 1e-8:
            blue = rng.normal(0.0, float(sigma), size=(h, w)).astype(np.float32)
        else:
            blue *= float(sigma) / std
        out[:, :, c] = blue
    return out


def add_image_gbn(
    img: Image.Image, sigma: float, seed: int, beta: float = 1.0
) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, c = x.shape
    noise = gaussian_blue_noise_field(h, w, c, sigma, seed, beta=beta)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def pure_gbn_image(size_wh, sigma, seed, beta: float = 1.0) -> Image.Image:
    w, h = size_wh
    noise = gaussian_blue_noise_field(h, w, 3, sigma, seed, beta=beta)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


# aliases used in verify loop names below
add_image_gaussian_noise = add_image_gbn
pure_gauss_image = pure_gbn_image


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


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
def free_decode(model, processor, image, prompt, max_new_tokens=8) -> str:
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
    return {"pred": pred, "letter_logprob": best}


def make_vecs(recipe, hs_c, hs_n, hs_np, hs_p, layers):
    out = {}
    for L in layers:
        if recipe == "noisy_m_noisyσ":
            v = hs_n[L] - hs_np[L]
        elif recipe == "clear_m_noisy":
            v = hs_c[L] - hs_n[L]
        elif recipe == "noisy_m_pureσ":
            v = hs_n[L] - hs_p[L]
        elif recipe == "clear_m_noisyσ":
            v = hs_c[L] - hs_np[L]
        else:
            raise ValueError(recipe)
        out[int(L)] = v.contiguous()
    return out


def summarize(rows, config_names):
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
    out = {"overall": {}, "delta_vs_baseline": {}, "by_category": {}, "by_l2": {}}
    for name in config_names:
        rs = by.get(name, [])
        if not rs:
            continue
        acc = float(np.mean([r["correct"] for r in rs]))
        out["overall"][name] = {
            "n": len(rs),
            "acc": round(acc, 4),
            "correct": int(sum(r["correct"] for r in rs)),
        }
    base = out["overall"].get("baseline", {}).get("acc")
    if base is not None:
        for name, row in out["overall"].items():
            if name == "baseline":
                continue
            out["delta_vs_baseline"][name] = {
                "delta_acc": round(row["acc"] - base, 4),
                "baseline_acc": base,
                "steered_acc": row["acc"],
                "correct_delta": row["correct"] - out["overall"]["baseline"]["correct"],
            }
    # by category / l2 for baseline + best later
    for key in ("category", "l2"):
        bucket = {}
        for r in rows:
            bucket.setdefault((r[key], r["config"]), []).append(r)
        out[f"by_{key}"] = {}
        for (g, cfg), rs in bucket.items():
            out[f"by_{key}"].setdefault(g, {})[cfg] = {
                "n": len(rs),
                "acc": round(float(np.mean([x["correct"] for x in rs])), 4),
            }
    if out["delta_vs_baseline"]:
        best = max(
            out["delta_vs_baseline"].items(),
            key=lambda kv: (kv[1]["delta_acc"], kv[1]["steered_acc"]),
        )
        out["best"] = {"config": best[0], **best[1]}
    return out


def main():
    import argparse
    from collections import defaultdict

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--sample_ids", type=Path, default=SAMPLE_IDS_DEFAULT)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=7)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--gbn_beta", type=float, default=1.0, help="spectral |f|^beta for GBN")
    p.add_argument("--layers", nargs="+", type=int, default=[22, 24, 26, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.75, 1.0, 1.5, 2.0])
    p.add_argument(
        "--sigmas",
        nargs="+",
        type=float,
        default=[160, 240, 320, 400, 480],
    )
    p.add_argument(
        "--recipes",
        nargs="+",
        default=["noisy_m_noisyσ"],
        help="GBN replaces white Gaussian in *σ recipes",
    )
    p.add_argument("--verify_topk", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=8)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    def add_extra(img, sigma, seed):
        return add_image_gbn(img, sigma, seed, beta=args.gbn_beta)

    def pure_extra(size_wh, sigma, seed):
        return pure_gbn_image(size_wh, sigma, seed, beta=args.gbn_beta)

    # Build config list
    configs = [{"name": "baseline", "recipe": None, "layer": None, "gamma": 0.0, "sigma": None}]
    for recipe in args.recipes:
        if recipe == "clear_m_noisy":
            for L in args.layers:
                for g in args.gammas:
                    configs.append(
                        {
                            "name": f"{recipe}|L{L}|g{g:g}",
                            "recipe": recipe,
                            "layer": L,
                            "gamma": g,
                            "sigma": None,
                        }
                    )
        else:
            for sigma in args.sigmas:
                for L in args.layers:
                    for g in args.gammas:
                        configs.append(
                            {
                                "name": f"{recipe}|L{L}|g{g:g}|σ{sigma:g}",
                                "recipe": recipe,
                                "layer": L,
                                "gamma": g,
                                "sigma": float(sigma),
                            }
                        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results_letter.jsonl"
    # resume-safe
    done = set()
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rows.append(r)
                done.add((r["aug"], int(r["index"]), r["config"]))

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench (reasoning subset / fixed sample_ids)...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    if args.sample_ids and args.sample_ids.exists():
        sample_meta = json.loads(args.sample_ids.read_text())
        idxs = [int(s["ds_i"]) for s in sample_meta]
        print(f"loaded sample_ids from {args.sample_ids} n={len(idxs)}", flush=True)
    else:
        reason_idxs = [i for i, r in enumerate(dataset) if is_reasoning(r)]
        rng = np.random.default_rng(args.sample_seed)
        if len(reason_idxs) < args.n:
            raise SystemExit(f"Only {len(reason_idxs)} reasoning items, need {args.n}")
        # stratified by L2
        by_l2 = defaultdict(list)
        for i in reason_idxs:
            by_l2[dataset[i]["L2-category"]].append(i)
        idxs = []
        # proportional then fill
        target = args.n
        for l2, members in by_l2.items():
            k = max(1, int(round(len(members) / len(reason_idxs) * target)))
            k = min(k, len(members))
            idxs.extend(rng.choice(members, size=k, replace=False).tolist())
        idxs = sorted(set(idxs))
        if len(idxs) > target:
            idxs = sorted(rng.choice(idxs, size=target, replace=False).tolist())
        while len(idxs) < target:
            extra = [i for i in reason_idxs if i not in idxs]
            idxs.append(int(rng.choice(extra)))
            idxs = sorted(set(idxs))
        idxs = idxs[:target]
        sample_meta = [
            {
                "ds_i": i,
                "index": int(dataset[i]["index"]),
                "category": dataset[i]["category"],
                "l2": dataset[i]["L2-category"],
            }
            for i in idxs
        ]

    from collections import Counter

    dump(args.out_dir / "sample_ids.json", sample_meta)
    print(
        f"n={len(idxs)} "
        f"cats={dict(Counter(m['category'] for m in sample_meta))} "
        f"l2={dict(Counter(m['l2'] for m in sample_meta))}",
        flush=True,
    )
    print(
        f"configs={len(configs)} (incl baseline) layers={args.layers} "
        f"gammas={args.gammas} sigmas={args.sigmas} recipes={args.recipes} "
        f"gbn_beta={args.gbn_beta}",
        flush=True,
    )

    dump(
        args.out_dir / "run_config.json",
        {
            "goal": "best GBN recipe for reasoning under noise",
            "noise": {
                "type": "gaussian_blue_noise",
                "definition": "FFT white N(0,1) * |f|^beta, DC=0, rescale to std=sigma",
                "beta": args.gbn_beta,
            },
            "selection": {
                "sample_ids_source": str(args.sample_ids) if args.sample_ids else None,
                "categories": sorted(REASONING_CATS),
                "l2": sorted(REASONING_L2),
                "n": len(idxs),
                "sample_seed": args.sample_seed,
            },
            "severity": args.severity,
            "augs": args.augs,
            "layers": args.layers,
            "gammas": args.gammas,
            "sigmas": args.sigmas,
            "recipes": args.recipes,
            "n_configs": len(configs),
            "scoring": "letter_logprob",
            "compare_white_gauss": "qwen25_mmbench_recipe_search_reasoning50_noisy_m_noisyσ",
        },
    )

    # quick GBN visual check
    preview_dir = args.out_dir / "gbn_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    demo = Image.new("RGB", (256, 256), (128, 128, 128))
    for s in [160, 320, 480]:
        add_extra(demo, s, 0).save(preview_dir / f"gray_plus_gbn_s{s}.png")
        pure_extra((256, 256), s, 1).save(preview_dir / f"pure_gbn_s{s}.png")
    print(f"wrote GBN previews to {preview_dir}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    tok = processor.tokenizer
    layer_modules = get_layers(model)
    layers = list(args.layers)
    print(f"resume done_keys={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    config_names = [c["name"] for c in configs]

    with jsonl.open("a") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            cat = data["category"]
            l2 = data["L2-category"]
            need_any = any(
                (aug, mm_idx, c["name"]) not in done for aug in args.augs for c in configs
            )
            if not need_any:
                continue

            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)
            options = {
                L: data[L]
                for L in "ABCD"
                if data.get(L) and str(data.get(L)).lower() not in ("nan", "none", "")
            }
            answer = str(data["answer"]).strip().upper()

            # clear HS once
            _, hs_c = prefill(model, processor, clean, prompt, True, layers)

            for aug_name in args.augs:
                need = [c for c in configs if (aug_name, mm_idx, c["name"]) not in done]
                if not need:
                    continue

                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                noisy = augmenter([clean], j)[0]
                logits_n, hs_n = prefill(model, processor, noisy, prompt, True, layers)
                base_sc = pred_from_logits(logits_n, tok, options)

                # cache sigma HS
                hs_np_by = {}
                hs_p_by = {}
                needed_sigmas = sorted(
                    {
                        float(c["sigma"])
                        for c in need
                        if c["sigma"] is not None
                    }
                )
                for sigma in needed_sigmas:
                    noisy_plus = add_extra(
                        noisy,
                        sigma,
                        stable_seed(
                            args.seed, "extraGBN", mm_idx, aug_name, args.severity, int(sigma)
                        ),
                    )
                    pure = pure_extra(
                        noisy.size,
                        sigma,
                        stable_seed(
                            args.seed, "pureGBN", mm_idx, aug_name, args.severity, int(sigma)
                        ),
                    )
                    _, hs_np_by[sigma] = prefill(
                        model, processor, noisy_plus, prompt, True, layers
                    )
                    _, hs_p_by[sigma] = prefill(
                        model, processor, pure, prompt, True, layers
                    )

                # clear_m_noisy vecs once
                vecs_clear = make_vecs("clear_m_noisy", hs_c, hs_n, None, None, layers)

                for cfg in need:
                    if cfg["name"] == "baseline":
                        sc = base_sc
                    else:
                        recipe = cfg["recipe"]
                        if recipe == "clear_m_noisy":
                            vecs = vecs_clear
                        else:
                            sigma = float(cfg["sigma"])
                            vecs = make_vecs(
                                recipe,
                                hs_c,
                                hs_n,
                                hs_np_by[sigma],
                                hs_p_by[sigma],
                                layers,
                            )
                        hooks = []
                        try:
                            hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(hk)
                            logits_s, _ = prefill(
                                model, processor, noisy, prompt, False, layers
                            )
                            sc = pred_from_logits(logits_s, tok, options)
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
                        "config": cfg["name"],
                        "recipe": cfg["recipe"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "sigma": cfg["sigma"],
                        "answer": answer,
                        "pred": sc["pred"],
                        "correct": sc["pred"] == answer,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)
                    done.add((aug_name, mm_idx, cfg["name"]))
                    n_run += 1

                del hs_n, hs_np_by, hs_p_by
                torch.cuda.empty_cache()

            del hs_c
            if (j + 1) % 2 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                summary = summarize(rows, config_names)
                dump(args.out_dir / "summary_letter.json", summary)
                ranked = sorted(
                    summary.get("delta_vs_baseline", {}).items(),
                    key=lambda kv: (-kv[1]["delta_acc"], -kv[1]["steered_acc"]),
                )
                dump(args.out_dir / "ranked_deltas.json", ranked[:50])

    summary = summarize(rows, config_names)
    dump(args.out_dir / "summary_letter.json", summary)
    ranked = sorted(
        summary.get("delta_vs_baseline", {}).items(),
        key=lambda kv: (-kv[1]["delta_acc"], -kv[1]["steered_acc"]),
    )
    dump(args.out_dir / "ranked_deltas.json", ranked)

    print("\n=== LETTER TOP 15 (reasoning-only) ===", flush=True)
    print(f"baseline acc={summary['overall'].get('baseline',{})}", flush=True)
    for name, d in ranked[:15]:
        print(
            f"  {d['delta_acc']:+.4f}  acc={d['steered_acc']:.4f}  Δcorr={d['correct_delta']:+d}  {name}",
            flush=True,
        )

    # Best per recipe family
    print("\n=== BEST PER RECIPE FAMILY ===", flush=True)
    by_rec = defaultdict(list)
    for name, d in ranked:
        rec = name.split("|")[0]
        by_rec[rec].append((name, d))
    for rec, items in by_rec.items():
        n, d = items[0]
        print(f"  {rec}: {d['delta_acc']:+.4f}  {n}", flush=True)

    # Free-decode verify top-K
    topk = [name for name, _ in ranked[: args.verify_topk]]
    if topk:
        print(f"\n=== FREE-DECODE VERIFY top{len(topk)} ===", flush=True)
        vjsonl = args.out_dir / "pair_results_verify_free.jsonl"
        vrows = []
        # parse topk into configs
        verify_cfgs = [c for c in configs if c["name"] in topk or c["name"] == "baseline"]
        with vjsonl.open("w") as fout:
            for j, di in enumerate(idxs):
                data = dataset[int(di)]
                mm_idx = int(data["index"])
                cat = data["category"]
                l2 = data["L2-category"]
                prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
                clean = images[0]
                if not isinstance(clean, Image.Image):
                    clean = Image.open(clean).convert("RGB")
                else:
                    clean = clean.convert("RGB")
                clean = resize_max(clean, args.max_side)
                answer = str(data["answer"]).strip().upper()
                _, hs_c = prefill(model, processor, clean, prompt, True, layers)

                for aug_name in args.augs:
                    params = vr_aug.get_aug_params(aug_name, args.severity)
                    augmenter = make_augmenter(aug_name, params, args.aug_seed)
                    noisy = augmenter([clean], j)[0]
                    _, hs_n = prefill(model, processor, noisy, prompt, True, layers)

                    sigmas_needed = sorted(
                        {
                            float(c["sigma"])
                            for c in verify_cfgs
                            if c["sigma"] is not None
                        }
                    )
                    hs_np_by, hs_p_by = {}, {}
                    for sigma in sigmas_needed:
                        noisy_plus = add_extra(
                            noisy,
                            sigma,
                            stable_seed(
                                args.seed,
                                "extraGBN",
                                mm_idx,
                                aug_name,
                                args.severity,
                                int(sigma),
                            ),
                        )
                        pure = pure_extra(
                            noisy.size,
                            sigma,
                            stable_seed(
                                args.seed,
                                "pureGBN",
                                mm_idx,
                                aug_name,
                                args.severity,
                                int(sigma),
                            ),
                        )
                        _, hs_np_by[sigma] = prefill(
                            model, processor, noisy_plus, prompt, True, layers
                        )
                        _, hs_p_by[sigma] = prefill(
                            model, processor, pure, prompt, True, layers
                        )

                    for cfg in verify_cfgs:
                        if cfg["name"] == "baseline":
                            text = free_decode(
                                model, processor, noisy, prompt, args.max_new_tokens
                            )
                        else:
                            recipe = cfg["recipe"]
                            if recipe == "clear_m_noisy":
                                vecs = make_vecs(
                                    recipe, hs_c, hs_n, None, None, layers
                                )
                            else:
                                sigma = float(cfg["sigma"])
                                vecs = make_vecs(
                                    recipe,
                                    hs_c,
                                    hs_n,
                                    hs_np_by[sigma],
                                    hs_p_by[sigma],
                                    layers,
                                )
                            hooks = []
                            try:
                                hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                hooks.append(hk)
                                text = free_decode(
                                    model, processor, noisy, prompt, args.max_new_tokens
                                )
                            finally:
                                for h in hooks:
                                    h.detach()
                        pred = extract_answer_letter(text)
                        rec = {
                            "index": mm_idx,
                            "aug": aug_name,
                            "category": cat,
                            "l2": l2,
                            "config": cfg["name"],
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

        vsum = summarize(vrows, [c["name"] for c in verify_cfgs])
        dump(args.out_dir / "summary_verify_free.json", vsum)
        vranked = sorted(
            vsum.get("delta_vs_baseline", {}).items(),
            key=lambda kv: (-kv[1]["delta_acc"], -kv[1]["steered_acc"]),
        )
        dump(args.out_dir / "ranked_verify_free.json", vranked)
        print("VERIFY TOP:", flush=True)
        print(f"  baseline {vsum['overall'].get('baseline')}", flush=True)
        for name, d in vranked:
            print(
                f"  {d['delta_acc']:+.4f}  acc={d['steered_acc']:.4f}  {name}",
                flush=True,
            )

    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
