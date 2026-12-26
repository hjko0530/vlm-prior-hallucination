#!/usr/bin/env python3
"""VLM-RobustBench MMBench × gaussian_noise: Qwen2.5-VL-7B baseline vs noisy−pureGauss steer.

Steering recipe (same as Visual-CounterFact / POPE img-minus-gauss):
  v = h_last(noisy_image) − h_last(pure_gauss480)
  apply MeanAddHook(v, gamma) on the SAME noisy image at chosen LLM layer.

Uses VLM-RobustBench aug.py gaussian_noise severities and MMBench 20% stratified
sampling (seed=42) as in https://github.com/saxenarohit/vlm_robustbench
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
from infer_utils import (  # noqa: E402
    DATASET_CONFIGS,
    apply_sampling,
    make_augmenter,
    process_prompt_generic,
)

OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_gauss_noisy_minus_gauss_steer"
)


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((int(r["severity"]), int(r["index"]), r["config"]))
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


def score_letter(response: str, answer: str) -> dict:
    pred = extract_answer_letter(response)
    ans = str(answer).strip().upper()
    return {
        "pred": pred,
        "correct": bool(pred) and pred == ans,
        "response": response,
    }


def summarize(jsonl: Path, configs, severities) -> dict:
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((int(r["severity"]), r["config"]), []).append(r)
    summary = {"by_severity": {}, "delta_vs_baseline": {}}
    for sev in severities:
        summary["by_severity"][str(sev)] = {}
        base_acc = None
        for cfg in configs:
            rs = by.get((sev, cfg["name"]), [])
            if not rs:
                continue
            acc = float(np.mean([r["correct"] for r in rs]))
            row = {
                "n": len(rs),
                "acc": round(acc, 4),
                "correct": int(sum(r["correct"] for r in rs)),
            }
            summary["by_severity"][str(sev)][cfg["name"]] = row
            if cfg["name"] == "baseline":
                base_acc = acc
        if base_acc is not None:
            for cfg in configs:
                if cfg["name"] == "baseline":
                    continue
                row = summary["by_severity"][str(sev)].get(cfg["name"])
                if not row:
                    continue
                d = row["acc"] - base_acc
                summary["delta_vs_baseline"].setdefault(cfg["name"], {})[str(sev)] = {
                    "delta_acc": round(d, 4),
                    "baseline_acc": round(base_acc, 4),
                    "steered_acc": row["acc"],
                    "n": row["n"],
                }
    return summary


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--layers", nargs="+", type=int, default=[27])
    p.add_argument("--gammas", nargs="+", type=float, default=[5.0])
    p.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--pure_sigma", type=float, default=480.0)
    p.add_argument("--sample_ratio", type=float, default=0.2)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--hf_cache", type=str, default=str(HERE.parent / ".cache" / "hf_datasets"))
    p.add_argument("--include_clean", action="store_true",
                    help="Also eval severity=0 (no gaussian_noise) with same steer")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_DATASETS_CACHE", args.hf_cache)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"noisy_v|L{L}|g{g:g}", "layer": L, "gamma": g})

    severities = list(args.severities)
    if args.include_clean and 0 not in severities:
        severities = [0] + severities

    prompts_path = Path(str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"))
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "model": str(args.model_path),
            "benchmark": "vlm_robustbench",
            "dataset": "lmms-lab/MMBench",
            "variant": "en",
            "split": "dev",
            "augmentation": "gaussian_noise",
            "severities": severities,
            "severity_stds": {
                str(s): (None if s == 0 else float(vr_aug.SEVERITY_PARAMS["gaussian_noise"][s - 1]))
                for s in severities
            },
            "sample_ratio": args.sample_ratio,
            "sample_seed": args.sample_seed,
            "aug_seed": args.aug_seed,
            "layers": args.layers,
            "gammas": args.gammas,
            "pure_sigma": args.pure_sigma,
            "vector": "h_noisy - h_pure_gauss480 (per sample, last prompt token)",
            "prompt_suffix": prompt_suffix,
            "configs": [c["name"] for c in configs],
        },
    )

    print("Loading MMBench en/dev ...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    dataset = apply_sampling(
        dataset,
        sample_ratio=args.sample_ratio,
        stratified=True,
        stratify_field="category",
        seed=args.sample_seed,
    )
    print(f"n_samples={len(dataset)}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)} configs={[c['name'] for c in configs]}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for sev in severities:
            if sev == 0:
                augmenter = make_augmenter("none", {}, args.aug_seed)
                std = None
            else:
                params = vr_aug.get_aug_params("gaussian_noise", sev)
                augmenter = make_augmenter("gaussian_noise", params, args.aug_seed)
                std = float(params["std"])
            print(f"\n######## gaussian_noise sev={sev} std={std} ########", flush=True)

            for i in range(len(dataset)):
                data = dataset[i]
                idx = int(data["index"])
                need = [c for c in configs if (sev, idx, c["name"]) not in done]
                if not need:
                    continue

                prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
                if not images:
                    continue
                clean = images[0]
                if not isinstance(clean, Image.Image):
                    clean = Image.open(clean).convert("RGB")
                else:
                    clean = clean.convert("RGB")
                w, h = clean.size
                scale = min(1.0, float(args.max_side) / max(w, h))
                if scale < 1.0:
                    clean = clean.resize(
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        Image.Resampling.LANCZOS,
                    )

                noisy = augmenter([clean], i)[0]
                gauss = pure_gauss_image(
                    noisy.size,
                    args.pure_sigma,
                    stable_seed(args.seed, "mmbench", idx, sev, "pure_gauss"),
                )

                hs_n = prefill_hs(model, processor, noisy, prompt, args.layers)
                hs_g = prefill_hs(model, processor, gauss, prompt, args.layers)
                vecs = {L: (hs_n[L] - hs_g[L]).contiguous() for L in args.layers}

                answer = str(data["answer"]).strip().upper()
                for cfg in need:
                    if cfg["name"] == "baseline":
                        text = free_decode(
                            model, processor, noisy, prompt, args.max_new_tokens
                        )
                        sc = score_letter(text, answer)
                    else:
                        hooks = []
                        try:
                            h = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            h.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(h)
                            text = free_decode(
                                model, processor, noisy, prompt, args.max_new_tokens
                            )
                            sc = score_letter(text, answer)
                        finally:
                            for hk in hooks:
                                hk.detach()

                    rec = {
                        "severity": sev,
                        "std": std,
                        "index": idx,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "category": data.get("category"),
                        "answer": answer,
                        "pred": sc["pred"],
                        "correct": sc["correct"],
                        "response": sc["response"],
                        "vnorm": {str(L): float(vecs[L].norm()) for L in args.layers},
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((sev, idx, cfg["name"]))
                    n_run += 1

                if (i + 1) % 10 == 0:
                    dt = time.time() - t0
                    print(
                        f"  sev={sev} {i+1}/{len(dataset)} ran={n_run} "
                        f"{n_run/max(dt,1):.2f} cfg/s",
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                    summary = summarize(jsonl, configs, severities)
                    dump(args.out_dir / "summary.json", summary)

    summary = summarize(jsonl, configs, severities)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
