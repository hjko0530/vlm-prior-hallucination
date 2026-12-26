#!/usr/bin/env python3
"""Full VLM-RobustBench-style eval with top clear_m_noisy recipes.

Protocol: MMBench en/dev, 20% stratified (seed=42), 4 noise augs @ sev=3.
Vector: v = h(clear) - h(noisy), applied ON noisy image.
Configs: baseline + top-3 from recipe search.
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
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import (  # noqa: E402
    DATASET_CONFIGS,
    apply_sampling,
    make_augmenter,
    process_prompt_generic,
)

NOISE_AUGS = ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"]
# Top-3 free-decode verified recipes from n50 search
DEFAULT_STEERS = [
    {"name": "clear_m_noisy|L24|g1.5", "layer": 24, "gamma": 1.5},
    {"name": "clear_m_noisy|L27|g1", "layer": 27, "gamma": 1.0},
    {"name": "clear_m_noisy|L22|g1.5", "layer": 22, "gamma": 1.5},
]
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_top3_clear_m_noisy_full20"
)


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
            # per-aug deltas
            out["delta_vs_baseline"][name]["by_aug"] = {}
            for a in augs:
                b = out["by_aug"][a].get("baseline")
                s = out["by_aug"][a].get(name)
                if b and s:
                    out["delta_vs_baseline"][name]["by_aug"][a] = {
                        "delta_acc": round(s["acc"] - b["acc"], 4),
                        "baseline_acc": b["acc"],
                        "steered_acc": s["acc"],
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
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_ratio", type=float, default=0.2)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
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
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}] + steers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": "VLM-RobustBench MMBench 20% stratified",
            "vector": "h(clear) - h(noisy) applied ON noisy",
            "severity": args.severity,
            "augs": args.augs,
            "sample_ratio": args.sample_ratio,
            "sample_seed": args.sample_seed,
            "configs": [c["name"] for c in configs],
            "steers": steers,
            "scoring": "free_decode_letter",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    dataset = apply_sampling(
        dataset,
        sample_ratio=args.sample_ratio,
        stratified=True,
        stratify_field="category",
        seed=args.sample_seed,
    )
    print(f"n_samples={len(dataset)} configs={[c['name'] for c in configs]}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for j in range(len(dataset)):
            data = dataset[j]
            mm_idx = int(data["index"])
            need_any = any(
                (aug, mm_idx, cfg["name"]) not in done
                for aug in args.augs
                for cfg in configs
            )
            if not need_any:
                continue

            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            if not images:
                continue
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

            # clear HS once (only layers needed)
            hs_c = prefill_hs(model, processor, clean, prompt, layers)

            for aug_name in args.augs:
                need = [
                    c
                    for c in configs
                    if (aug_name, mm_idx, c["name"]) not in done
                ]
                if not need:
                    continue

                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                noisy = augmenter([clean], j)[0]

                hs_n = prefill_hs(model, processor, noisy, prompt, layers)
                vecs = {L: (hs_c[L] - hs_n[L]).contiguous() for L in layers}

                for cfg in need:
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
                    pred = extract_answer_letter(text)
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
                        "pred": pred,
                        "correct": bool(pred) and pred == answer,
                        "response": text,
                        "vnorm": {str(L): float(vecs[L].norm()) for L in layers},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add((aug_name, mm_idx, cfg["name"]))
                    n_run += 1

                del hs_n
                torch.cuda.empty_cache()

            del hs_c
            if (j + 1) % 10 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(dataset)} ran={n_run} "
                    f"{n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(args.out_dir / "summary.json", summarize(jsonl, configs, args.augs))

    summary = summarize(jsonl, configs, args.augs)
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
