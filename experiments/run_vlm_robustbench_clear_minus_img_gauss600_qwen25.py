#!/usr/bin/env python3
"""MMBench: v = h(I) − h(I+σ600), applied on the original image I.

Random subsample; baseline vs steered free-decode letter answers.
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
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, process_prompt_generic  # noqa: E402

OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_clear_minus_img_gauss600_n50"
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


def summarize(rows, configs):
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
    base = by.get("baseline", [])
    base_acc = float(np.mean([r["correct"] for r in base])) if base else None
    out = {"n": len(base), "by_config": {}, "delta_vs_baseline": {}}
    for cfg in configs:
        rs = by.get(cfg["name"], [])
        if not rs:
            continue
        acc = float(np.mean([r["correct"] for r in rs]))
        out["by_config"][cfg["name"]] = {
            "n": len(rs),
            "acc": round(acc, 4),
            "correct": int(sum(r["correct"] for r in rs)),
        }
        if cfg["name"] != "baseline" and base_acc is not None:
            out["delta_vs_baseline"][cfg["name"]] = {
                "delta_acc": round(acc - base_acc, 4),
                "baseline_acc": round(base_acc, 4),
                "steered_acc": round(acc, 4),
            }
    # paired flips
    idx_map = {}
    for r in rows:
        idx_map.setdefault(r["index"], {})[r["config"]] = r
    flips = {}
    for cfg in configs:
        if cfg["name"] == "baseline":
            continue
        hurt = help_ = both_ok = both_fail = 0
        for m in idx_map.values():
            if "baseline" not in m or cfg["name"] not in m:
                continue
            b, s = m["baseline"], m[cfg["name"]]
            if b["correct"] and s["correct"]:
                both_ok += 1
            elif (not b["correct"]) and (not s["correct"]):
                both_fail += 1
            elif b["correct"] and not s["correct"]:
                hurt += 1
            else:
                help_ += 1
        flips[cfg["name"]] = {
            "hurt": hurt,
            "help": help_,
            "both_ok": both_ok,
            "both_fail": both_fail,
        }
    out["paired_flips"] = flips
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--layers", nargs="+", type=int, default=[19, 27])
    p.add_argument("--gammas", nargs="+", type=float, default=[1.0, 5.0])
    p.add_argument("--sigma", type=float, default=600.0)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=2)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    if jsonl.exists():
        jsonl.unlink()

    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"clear_minus_imgσ|L{L}|g{g:g}", "layer": L, "gamma": g})

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "vector": f"h(I) - h(I+N(0,{args.sigma})) on original I",
            "sigma": args.sigma,
            "n": args.n,
            "sample_seed": args.sample_seed,
            "layers": args.layers,
            "gammas": args.gammas,
            "configs": [c["name"] for c in configs],
            "model": str(args.model_path),
            "dataset": "lmms-lab/MMBench en/dev",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=min(args.n, len(dataset)), replace=False).tolist())
    print(f"n={len(idxs)} idxs_head={idxs[:10]}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)

    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            if not images:
                continue
            pil = images[0]
            if not isinstance(pil, Image.Image):
                pil = Image.open(pil).convert("RGB")
            else:
                pil = pil.convert("RGB")
            w, h = pil.size
            scale = min(1.0, float(args.max_side) / max(w, h))
            if scale < 1.0:
                pil = pil.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.Resampling.LANCZOS,
                )

            noisy = add_image_gaussian_noise(
                pil,
                args.sigma,
                stable_seed(args.seed, "img_gauss", mm_idx, int(args.sigma)),
            )

            hs_c = prefill_hs(model, processor, pil, prompt, args.layers)
            hs_n = prefill_hs(model, processor, noisy, prompt, args.layers)
            vecs = {L: (hs_c[L] - hs_n[L]).contiguous() for L in args.layers}

            answer = str(data["answer"]).strip().upper()
            for cfg in configs:
                if cfg["name"] == "baseline":
                    text = free_decode(model, processor, pil, prompt, args.max_new_tokens)
                    sc = score_letter(text, answer)
                else:
                    hooks = []
                    try:
                        hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                        hk.attach(layer_modules[cfg["layer"] - 1])
                        hooks.append(hk)
                        text = free_decode(
                            model, processor, pil, prompt, args.max_new_tokens
                        )
                        sc = score_letter(text, answer)
                    finally:
                        for h in hooks:
                            h.detach()

                rec = {
                    "index": mm_idx,
                    "dataset_pos": int(di),
                    "config": cfg["name"],
                    "layer": cfg["layer"],
                    "gamma": cfg["gamma"],
                    "category": data.get("category"),
                    "question": data.get("question"),
                    "options": {L: data.get(L) for L in "ABCD"},
                    "answer": answer,
                    "pred": sc["pred"],
                    "correct": sc["correct"],
                    "response": sc["response"],
                    "vnorm": {str(L): float(vecs[L].norm()) for L in args.layers},
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                rows.append(rec)

            if (j + 1) % 5 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  {j+1}/{len(idxs)} rows={len(rows)} {len(rows)/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(args.out_dir / "summary.json", summarize(rows, configs))
                torch.cuda.empty_cache()

    summary = summarize(rows, configs)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
