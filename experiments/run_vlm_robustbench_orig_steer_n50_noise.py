#!/usr/bin/env python3
"""Original-style pure-noise steering (NO description): v = h(noisy)-h(pureσ).

Protocol:
  1. noisy = MMBench + VLM-RobustBench noise
  2. pure  = N(0, σ) gray-centered image (HS only)
  3. baseline free-decode on noisy with standard VQA prompt
  4. v = h_last(noisy) - h_last(pure) under the SAME VQA prompt
  5. steered free-decode on noisy with MeanAddHook(v, γ)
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
DEFAULT_STEERS = [
    {"name": "noisy_m_pureσ|L26|g1|σ480", "layer": 26, "gamma": 1.0, "sigma": 480.0},
    {"name": "noisy_m_pureσ|L27|g1|σ480", "layer": 27, "gamma": 1.0, "sigma": 480.0},
    {"name": "noisy_m_pureσ|L27|g1.5|σ480", "layer": 27, "gamma": 1.5, "sigma": 480.0},
    # also include best reasoning noisy_m_noisyσ for direct compare
    {"name": "noisy_m_noisyσ|L27|g2|σ160", "layer": 27, "gamma": 2.0, "sigma": 160.0, "mode": "noisy_plus"},
]
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_orig_steer_n50_noise"
)


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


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


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["aug"], int(r["index"]), r["config"]))
    return done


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


def summarize(jsonl: Path, configs, augs) -> dict:
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((r["aug"], r["config"]), []).append(r)
    out = {"overall": {}, "by_aug": {a: {} for a in augs}, "delta_vs_baseline": {}}
    for cfg in configs:
        name = cfg["name"]
        all_rs = []
        for a in augs:
            rs = by.get((a, name), [])
            all_rs.extend(rs)
            if rs:
                acc = float(np.mean([r["correct"] for r in rs]))
                out["by_aug"][a][name] = {
                    "n": len(rs),
                    "acc": round(acc, 4),
                    "correct": int(sum(r["correct"] for r in rs)),
                }
        if all_rs:
            acc = float(np.mean([r["correct"] for r in all_rs]))
            out["overall"][name] = {
                "n": len(all_rs),
                "acc": round(acc, 4),
                "correct": int(sum(r["correct"] for r in all_rs)),
            }
    base = out["overall"].get("baseline", {}).get("acc")
    if base is not None:
        for cfg in configs:
            name = cfg["name"]
            if name == "baseline" or name not in out["overall"]:
                continue
            row = out["overall"][name]
            out["delta_vs_baseline"][name] = {
                "delta_acc": round(row["acc"] - base, 4),
                "baseline_acc": base,
                "steered_acc": row["acc"],
                "correct_delta": row["correct"] - out["overall"]["baseline"]["correct"],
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

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=11)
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

    steers = DEFAULT_STEERS
    layers = sorted({s["layer"] for s in steers})
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0, "sigma": None}] + steers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "note": "NO description — original VQA prompt only",
            "protocol": [
                "1. noisy = MMBench + VRB noise",
                "2. contrast image = pureσ OR noisy+σ (per config mode)",
                "3. baseline free-decode on noisy",
                "4. v = h(noisy)-h(contrast) under standard VQA prompt",
                "5. steered free-decode on noisy",
            ],
            "severity": args.severity,
            "augs": args.augs,
            "n": args.n,
            "sample_seed": args.sample_seed,
            "configs": [c["name"] for c in configs],
            "steers": steers,
            "compare_to_failed_desc": "qwen25_mmbench_desc_steer_n50_noise",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
    dump(
        args.out_dir / "sample_ids.json",
        [
            {
                "ds_i": i,
                "index": int(dataset[i]["index"]),
                "category": dataset[i]["category"],
                "l2": dataset[i]["L2-category"],
            }
            for i in idxs
        ],
    )
    print(f"n={len(idxs)} configs={[c['name'] for c in configs]}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            need_any = any(
                (aug, mm_idx, cfg["name"]) not in done
                for aug in args.augs
                for cfg in configs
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
            answer = str(data["answer"]).strip().upper()

            for aug_name in args.augs:
                need = [c for c in configs if (aug_name, mm_idx, c["name"]) not in done]
                if not need:
                    continue

                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                noisy = augmenter([clean], j)[0]

                hs_n = prefill_hs(model, processor, noisy, prompt, layers)

                # cache contrast HS by (mode, sigma)
                contrast_hs = {}
                for cfg in need:
                    if cfg["name"] == "baseline":
                        continue
                    mode = cfg.get("mode", "pure")
                    sigma = float(cfg["sigma"])
                    key = (mode, sigma)
                    if key in contrast_hs:
                        continue
                    if mode == "noisy_plus":
                        contrast = add_image_gaussian_noise(
                            noisy,
                            sigma,
                            stable_seed(
                                args.seed, "extraσ", mm_idx, aug_name, args.severity, int(sigma)
                            ),
                        )
                    else:
                        contrast = pure_gauss_image(
                            noisy.size,
                            sigma,
                            stable_seed(
                                args.seed, "pureσ", mm_idx, aug_name, args.severity, int(sigma)
                            ),
                        )
                    contrast_hs[key] = prefill_hs(
                        model, processor, contrast, prompt, layers
                    )

                for cfg in need:
                    if cfg["name"] == "baseline":
                        text = free_decode(
                            model, processor, noisy, prompt, args.max_new_tokens
                        )
                        vnorm = None
                    else:
                        mode = cfg.get("mode", "pure")
                        sigma = float(cfg["sigma"])
                        hs_c = contrast_hs[(mode, sigma)]
                        vecs = {L: (hs_n[L] - hs_c[L]).contiguous() for L in layers}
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
                        vnorm = {str(L): float(vecs[L].norm()) for L in layers}

                    pred = extract_answer_letter(text)
                    rec = {
                        "sample_i": j,
                        "index": mm_idx,
                        "aug": aug_name,
                        "severity": args.severity,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "sigma": cfg.get("sigma"),
                        "mode": cfg.get("mode", "pure" if cfg["name"] != "baseline" else None),
                        "category": data.get("category"),
                        "l2": data.get("L2-category"),
                        "answer": answer,
                        "pred": pred,
                        "correct": bool(pred) and pred == answer,
                        "response": text,
                        "vnorm": vnorm,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add((aug_name, mm_idx, cfg["name"]))
                    n_run += 1

                del hs_n, contrast_hs
                torch.cuda.empty_cache()

            if (j + 1) % 5 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(args.out_dir / "summary.json", summarize(jsonl, configs, args.augs))

    summary = summarize(jsonl, configs, args.augs)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
