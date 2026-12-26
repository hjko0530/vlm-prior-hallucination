#!/usr/bin/env python3
"""Search mild steering recipes on the same 50 MMBench × noise setup.

Vector recipes (applied ON the VLM-RobustBench noisy image):
  noisy_m_noisyσ : h(noisy) - h(noisy+N(0,σ))     # prior recipe
  clear_m_noisy  : h(clear) - h(noisy)             # denoise direction
  noisy_m_pureσ  : h(noisy) - h(pure_gauss σ)      # prior POPE-style
  clear_m_noisyσ : h(clear) - h(noisy+N(0,σ))

Uses first-token letter logprob scoring (fast, less collapse-sensitive).
Optionally verifies top-K recipes with free decode.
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
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_recipe_search_n50_s480"
)


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))),
        Image.Resampling.LANCZOS,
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


def letter_forms(tokenizer, letter: str):
    cands = [letter, f" {letter}", f"{letter}.", f" {letter}."]
    seen = set()
    forms = []
    for c in cands:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if ids and ids[0] not in seen:
            seen.add(ids[0])
            forms.append(ids[0])
    return forms


def pred_from_logits(logits: torch.Tensor, tokenizer, options: dict) -> dict:
    lp = F.log_softmax(logits.float(), dim=-1)
    letters = [k for k in "ABCD" if k in options]
    best = {}
    for L in letters:
        ids = letter_forms(tokenizer, L)
        best[L] = float(max(lp[i].item() for i in ids))
    pred = max(best, key=best.get) if best else ""
    return {"pred": pred, "letter_logprob": best}


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=8) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def make_vecs(recipe: str, hs_c, hs_n, hs_np, hs_p, layers, unit: bool):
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
        v = v.contiguous()
        if unit:
            n = float(v.norm().clamp_min(1e-8))
            v = (v / n).contiguous()
        out[int(L)] = v
    return out


def summarize_rows(rows, configs):
    # overall + per aug
    by = {}
    for r in rows:
        by.setdefault((r["aug"], r["config"]), []).append(r)
    augs = sorted({r["aug"] for r in rows})
    out = {"overall": {}, "by_aug": {a: {} for a in augs}}
    for cfg in configs:
        name = cfg["name"]
        all_rs = [r for r in rows if r["config"] == name]
        if not all_rs:
            continue
        acc = float(np.mean([r["correct"] for r in all_rs]))
        out["overall"][name] = {
            "n": len(all_rs),
            "acc": round(acc, 4),
            "correct": int(sum(r["correct"] for r in all_rs)),
        }
        for a in augs:
            rs = by.get((a, name), [])
            if not rs:
                continue
            aacc = float(np.mean([r["correct"] for r in rs]))
            out["by_aug"][a][name] = {
                "n": len(rs),
                "acc": round(aacc, 4),
                "correct": int(sum(r["correct"] for r in rs)),
            }
    # deltas vs baseline
    base = out["overall"].get("baseline", {}).get("acc")
    deltas = {}
    if base is not None:
        for name, row in out["overall"].items():
            if name == "baseline":
                continue
            deltas[name] = {
                "delta_acc": round(row["acc"] - base, 4),
                "baseline_acc": base,
                "steered_acc": row["acc"],
                "correct_delta": row["correct"] - out["overall"]["baseline"]["correct"],
            }
    out["delta_vs_baseline"] = deltas
    # best
    if deltas:
        best = max(deltas.items(), key=lambda kv: (kv[1]["delta_acc"], kv[1]["steered_acc"]))
        out["best"] = {"config": best[0], **best[1]}
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--sigma", type=float, default=480.0)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--device", type=int, default=1)
    p.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=[16, 18, 20, 22, 24, 26, 27],
    )
    p.add_argument(
        "--gammas",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0],
    )
    p.add_argument(
        "--recipes",
        nargs="+",
        default=["noisy_m_noisyσ", "clear_m_noisy", "noisy_m_pureσ", "clear_m_noisyσ"],
    )
    p.add_argument("--also_unit", action="store_true", help="Also try L2-normalized vectors")
    p.add_argument("--verify_topk", type=int, default=5, help="Free-decode verify top-K recipes")
    p.add_argument("--max_new_tokens", type=int, default=8)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results_letter.jsonl"
    if jsonl.exists():
        jsonl.unlink()

    configs = [{"name": "baseline", "recipe": None, "layer": None, "gamma": 0.0, "unit": False}]
    for recipe in args.recipes:
        for unit in ([False, True] if args.also_unit else [False]):
            for L in args.layers:
                for g in args.gammas:
                    tag = f"{recipe}|L{L}|g{g:g}" + ("|unit" if unit else "")
                    configs.append(
                        {
                            "name": tag,
                            "recipe": recipe,
                            "layer": L,
                            "gamma": g,
                            "unit": unit,
                        }
                    )

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "n": args.n,
            "severity": args.severity,
            "sigma": args.sigma,
            "augs": args.augs,
            "sample_seed": args.sample_seed,
            "layers": args.layers,
            "gammas": args.gammas,
            "recipes": args.recipes,
            "also_unit": args.also_unit,
            "scoring": "first_token_letter_logprob",
            "n_configs": len(configs),
            "note": "mild gamma search; avoid collapse from g=5",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
    print(f"n={len(idxs)} n_configs={len(configs)}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    tok = processor.tokenizer
    layer_modules = get_layers(model)

    rows = []
    t0 = time.time()
    n_cfg_run = 0
    with jsonl.open("w") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)

            options = {}
            for Ltr in "ABCD":
                v = data.get(Ltr)
                if v and str(v).lower() not in ("nan", "none", ""):
                    options[Ltr] = v
            answer = str(data["answer"]).strip().upper()

            # clear HS once per sample
            _, hs_c = prefill(model, processor, clean, prompt, True, args.layers)

            for aug_name in args.augs:
                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                noisy = augmenter([clean], j)[0]
                noisy_plus = add_image_gaussian_noise(
                    noisy,
                    args.sigma,
                    stable_seed(args.seed, "extraσ", mm_idx, aug_name, args.severity),
                )
                pure = pure_gauss_image(
                    noisy.size,
                    args.sigma,
                    stable_seed(args.seed, "pureσ", mm_idx, aug_name, args.severity),
                )

                logits_n, hs_n = prefill(model, processor, noisy, prompt, True, args.layers)
                _, hs_np = prefill(model, processor, noisy_plus, prompt, True, args.layers)
                _, hs_p = prefill(model, processor, pure, prompt, True, args.layers)

                # baseline from noisy logits (no steer)
                base_sc = pred_from_logits(logits_n, tok, options)
                base_ok = base_sc["pred"] == answer

                # precompute vectors per recipe
                vec_cache = {}
                for recipe in args.recipes:
                    for unit in ([False, True] if args.also_unit else [False]):
                        key = (recipe, unit)
                        vec_cache[key] = make_vecs(
                            recipe, hs_c, hs_n, hs_np, hs_p, args.layers, unit
                        )

                for cfg in configs:
                    if cfg["name"] == "baseline":
                        sc = base_sc
                    else:
                        vecs = vec_cache[(cfg["recipe"], cfg["unit"])]
                        hooks = []
                        try:
                            hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(hk)
                            logits_s, _ = prefill(
                                model, processor, noisy, prompt, False, args.layers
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
                        "config": cfg["name"],
                        "recipe": cfg["recipe"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "unit": cfg["unit"],
                        "answer": answer,
                        "pred": sc["pred"],
                        "correct": sc["pred"] == answer,
                        "letter_logprob": sc.get("letter_logprob"),
                        "baseline_correct": base_ok,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    rows.append(rec)
                    n_cfg_run += 1

                del hs_n, hs_np, hs_p, logits_n
                torch.cuda.empty_cache()

            del hs_c
            if (j + 1) % 5 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(idxs)} cfgs={n_cfg_run} "
                    f"{n_cfg_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(args.out_dir / "summary_letter.json", summarize_rows(rows, configs))

    summary = summarize_rows(rows, configs)
    dump(args.out_dir / "summary_letter.json", summary)
    print(json.dumps({"best": summary.get("best"), "baseline": summary["overall"].get("baseline")}, indent=2), flush=True)

    # rank top deltas
    ranked = sorted(
        summary.get("delta_vs_baseline", {}).items(),
        key=lambda kv: (kv[1]["delta_acc"], kv[1]["steered_acc"]),
        reverse=True,
    )
    dump(args.out_dir / "ranked_deltas.json", ranked[:50])
    print("TOP 10 recipes:", flush=True)
    for name, d in ranked[:10]:
        print(
            f"  {d['delta_acc']:+.4f}  acc={d['steered_acc']:.4f}  "
            f"Δcorrect={d['correct_delta']:+d}  {name}",
            flush=True,
        )

    # free-decode verify top-K (and baseline)
    if args.verify_topk > 0 and ranked:
        top_names = ["baseline"] + [n for n, _ in ranked[: args.verify_topk]]
        verify_cfgs = [c for c in configs if c["name"] in top_names]
        # keep order: baseline + tops
        name_order = top_names
        verify_cfgs = sorted(verify_cfgs, key=lambda c: name_order.index(c["name"]))
        print(f"\nVerifying top-{args.verify_topk} with free decode...", flush=True)
        vrows = []
        vjsonl = args.out_dir / "pair_results_verify_free.jsonl"
        with vjsonl.open("w") as fout:
            for j, di in enumerate(idxs):
                data = dataset[int(di)]
                mm_idx = int(data["index"])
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
                _, hs_c = prefill(model, processor, clean, prompt, True, args.layers)

                for aug_name in args.augs:
                    params = vr_aug.get_aug_params(aug_name, args.severity)
                    augmenter = make_augmenter(aug_name, params, args.aug_seed)
                    noisy = augmenter([clean], j)[0]
                    noisy_plus = add_image_gaussian_noise(
                        noisy,
                        args.sigma,
                        stable_seed(args.seed, "extraσ", mm_idx, aug_name, args.severity),
                    )
                    pure = pure_gauss_image(
                        noisy.size,
                        args.sigma,
                        stable_seed(args.seed, "pureσ", mm_idx, aug_name, args.severity),
                    )
                    _, hs_n = prefill(model, processor, noisy, prompt, True, args.layers)
                    _, hs_np = prefill(model, processor, noisy_plus, prompt, True, args.layers)
                    _, hs_p = prefill(model, processor, pure, prompt, True, args.layers)

                    vec_cache = {}
                    for recipe in args.recipes:
                        for unit in ([False, True] if args.also_unit else [False]):
                            vec_cache[(recipe, unit)] = make_vecs(
                                recipe, hs_c, hs_n, hs_np, hs_p, args.layers, unit
                            )

                    for cfg in verify_cfgs:
                        if cfg["name"] == "baseline":
                            text = free_decode(
                                model, processor, noisy, prompt, args.max_new_tokens
                            )
                        else:
                            vecs = vec_cache[(cfg["recipe"], cfg["unit"])]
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
                            "sample_i": j,
                            "index": mm_idx,
                            "aug": aug_name,
                            "config": cfg["name"],
                            "answer": answer,
                            "pred": pred,
                            "correct": bool(pred) and pred == answer,
                            "response": text,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        vrows.append(rec)
                if (j + 1) % 10 == 0:
                    print(f"  verify sample {j+1}/{len(idxs)}", flush=True)
                torch.cuda.empty_cache()

        vsum = summarize_rows(vrows, verify_cfgs)
        dump(args.out_dir / "summary_verify_free.json", vsum)
        print("VERIFY FREE-DECODE:", json.dumps(vsum.get("best"), indent=2), flush=True)
        print(
            "VERIFY baseline:",
            json.dumps(vsum["overall"].get("baseline"), indent=2),
            flush=True,
        )
        for name, d in sorted(
            vsum.get("delta_vs_baseline", {}).items(),
            key=lambda kv: kv[1]["delta_acc"],
            reverse=True,
        ):
            print(
                f"  free {d['delta_acc']:+.4f} acc={d['steered_acc']:.4f} {name}",
                flush=True,
            )

    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
