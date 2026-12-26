#!/usr/bin/env python3
"""Robust setting demo: v = h(noisy) − h(noisy+σ600) on VLM-RobustBench noise types.

Inference image = VLM-RobustBench corrupted image (noisy).
Vector from same noisy image vs that image + additive N(0, σ600).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
    / "qwen25_mmbench_noisy_minus_noisyσ600_n5_demo"
)


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


@torch.no_grad()
def prefill_hs(model, processor, image, prompt, layers):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out
    return hs


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=16) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def score_letter(response: str, answer: str) -> dict:
    pred = extract_answer_letter(response)
    ans = str(answer).strip().upper()
    return {"pred": pred, "correct": bool(pred) and pred == ans, "response": response}


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))),
        Image.Resampling.LANCZOS,
    )


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--layers", nargs="+", type=int, default=[19, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[1.0, 5.0])
    p.add_argument("--sigma", type=float, default=600.0)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=1)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    if jsonl.exists():
        jsonl.unlink()

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append(
                {
                    "name": f"noisy_minus_noisyσ|L{L}|g{g:g}",
                    "layer": L,
                    "gamma": g,
                }
            )

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "setting": "robust",
            "vector": f"h(noisy) - h(noisy+N(0,{args.sigma})) applied ON noisy",
            "noisy_def": "VLM-RobustBench corruption at given severity",
            "sigma_extra": args.sigma,
            "severity": args.severity,
            "augs": args.augs,
            "n_samples": args.n,
            "sample_seed": args.sample_seed,
            "layers": args.layers,
            "gammas": args.gammas,
            "configs": [c["name"] for c in configs],
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
    print(f"samples idxs={idxs}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)

    rows = []
    showcase = []  # human-readable full IO
    t0 = time.time()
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
            clean_path = img_dir / f"s{j}_idx{mm_idx}_clean.png"
            clean.save(clean_path)

            options = {}
            for L in "ABCD":
                v = data.get(L)
                if v and str(v).lower() not in ("nan", "none", ""):
                    options[L] = v
            answer = str(data["answer"]).strip().upper()

            sample_block = {
                "sample_i": j,
                "mmbench_index": mm_idx,
                "category": data.get("category"),
                "question": data.get("question"),
                "hint": data.get("hint")
                if data.get("hint") and str(data.get("hint")).lower() not in ("nan", "none", "")
                else None,
                "options": options,
                "answer": answer,
                "prompt_full": prompt,
                "clean_image": str(clean_path),
                "by_aug": {},
            }

            for aug_name in args.augs:
                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                # sample_idx=j for reproducible aug seed offset (same as bench)
                noisy = augmenter([clean], j)[0]
                noisy_plus = add_image_gaussian_noise(
                    noisy,
                    args.sigma,
                    stable_seed(args.seed, "extra600", mm_idx, aug_name, args.severity),
                )

                noisy_path = img_dir / f"s{j}_idx{mm_idx}_{aug_name}_sev{args.severity}.png"
                noisy_plus_path = (
                    img_dir / f"s{j}_idx{mm_idx}_{aug_name}_sev{args.severity}_plusσ{int(args.sigma)}.png"
                )
                noisy.save(noisy_path)
                noisy_plus.save(noisy_plus_path)

                hs_n = prefill_hs(model, processor, noisy, prompt, args.layers)
                hs_np = prefill_hs(model, processor, noisy_plus, prompt, args.layers)
                vecs = {L: (hs_n[L] - hs_np[L]).contiguous() for L in args.layers}

                aug_out = {
                    "aug": aug_name,
                    "severity": args.severity,
                    "aug_params": params,
                    "noisy_image": str(noisy_path),
                    "noisy_plus_sigma_image": str(noisy_plus_path),
                    "vnorm": {str(L): float(vecs[L].norm()) for L in args.layers},
                    "outputs": {},
                }

                for cfg in configs:
                    if cfg["name"] == "baseline":
                        text = free_decode(
                            model, processor, noisy, prompt, args.max_new_tokens
                        )
                    else:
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
                    sc = score_letter(text, answer)
                    aug_out["outputs"][cfg["name"]] = {
                        "pred": sc["pred"],
                        "correct": sc["correct"],
                        "response": sc["response"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                    }
                    rec = {
                        "sample_i": j,
                        "index": mm_idx,
                        "aug": aug_name,
                        "severity": args.severity,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "category": data.get("category"),
                        "question": data.get("question"),
                        "options": options,
                        "answer": answer,
                        "pred": sc["pred"],
                        "correct": sc["correct"],
                        "response": sc["response"],
                        "noisy_image": str(noisy_path),
                        "prompt_full": prompt,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    rows.append(rec)

                sample_block["by_aug"][aug_name] = aug_out
                torch.cuda.empty_cache()

            showcase.append(sample_block)
            dt = time.time() - t0
            print(f"done sample {j+1}/{args.n} elapsed={dt:.1f}s", flush=True)

    # summary accuracy
    summary = {"n_samples": args.n, "severity": args.severity, "by_aug_config": {}}
    for aug_name in args.augs:
        summary["by_aug_config"][aug_name] = {}
        for cfg in configs:
            rs = [
                r
                for r in rows
                if r["aug"] == aug_name and r["config"] == cfg["name"]
            ]
            if not rs:
                continue
            acc = float(np.mean([r["correct"] for r in rs]))
            summary["by_aug_config"][aug_name][cfg["name"]] = {
                "n": len(rs),
                "acc": round(acc, 4),
                "correct": int(sum(r["correct"] for r in rs)),
            }

    dump(args.out_dir / "summary.json", summary)
    dump(args.out_dir / "showcase.json", showcase)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
