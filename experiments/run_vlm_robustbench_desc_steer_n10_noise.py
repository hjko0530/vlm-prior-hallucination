#!/usr/bin/env python3
"""Description-conditioned steering pilot: v = h(corr|desc+Q) - h(pureσ|desc+Q).

Pipeline per corrupted image:
  1) Caption prompt on corrupted image → detailed description
  2) Build VQA prompt = description + MMBench question/options
  3) Prefill that prompt on corrupted image and on pure Gauss σ
  4) v = h_last(corrupted) - h_last(pure_σ)
  5) Free-decode on corrupted with MeanAddHook(v, γ)

Pilot: n=10 MMBench × noise family @ sev=3.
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

DESC_PROMPT = (
    "Describe this image in detail for someone who cannot see it. "
    "Include: main objects and people, their attributes (color, size, pose), "
    "spatial layout, any visible text or numbers, and the overall scene/context. "
    "Be concrete and factual. Do not answer any question. Description:"
)

DEFAULT_STEERS = [
    {"name": "desc_steer|L26|g1|σ480", "layer": 26, "gamma": 1.0},
    {"name": "desc_steer|L27|g1|σ480", "layer": 27, "gamma": 1.0},
    {"name": "desc_steer|L27|g1.5|σ480", "layer": 27, "gamma": 1.5},
]

OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_desc_steer_n10_noise"
)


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


def build_vqa_prompt_with_desc(base_prompt: str, description: str) -> str:
    desc = (description or "").strip()
    if len(desc) > 1200:
        desc = desc[:1200].rstrip() + "..."
    return (
        f"Image description (from a visual captioner):\n{desc}\n\n"
        f"{base_prompt}"
    )


@torch.no_grad()
def generate_text(model, processor, image, prompt, max_new_tokens=128) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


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
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--sigma", type=float, default=480.0)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=11)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--desc_tokens", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=2)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    steers = DEFAULT_STEERS
    layers = sorted({s["layer"] for s in steers})
    configs = [
        {"name": "baseline", "layer": None, "gamma": 0.0},  # Q only, no desc, no steer
        {"name": "desc_only", "layer": None, "gamma": 0.0},  # Q+desc, no steer
    ] + steers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    desc_jsonl = args.out_dir / "descriptions.jsonl"

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": [
                "1. Generate detailed description from corrupted image",
                "2. Build VQA prompt = description + question/options",
                "3. Prefill prompt on corrupted and on pure Gauss sigma",
                "4. v = h(corrupted) - h(pure_sigma)",
                "5. Free-decode on corrupted with MeanAddHook(v, gamma)",
            ],
            "desc_prompt": DESC_PROMPT,
            "sigma_pure": args.sigma,
            "severity": args.severity,
            "augs": args.augs,
            "n": args.n,
            "sample_seed": args.sample_seed,
            "configs": [c["name"] for c in configs],
            "steers": steers,
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
    dump(
        args.out_dir / "sample_ids.json",
        [{"ds_i": i, "index": int(dataset[i]["index"]), "category": dataset[i]["category"],
          "l2": dataset[i]["L2-category"]} for i in idxs],
    )
    print(
        f"n={len(idxs)} sigma_pure={args.sigma} augs={args.augs} "
        f"configs={[c['name'] for c in configs]}",
        flush=True,
    )

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout, desc_jsonl.open("a") as dout:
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

            base_prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)
            answer = str(data["answer"]).strip().upper()

            for aug_name in args.augs:
                need = [
                    c for c in configs if (aug_name, mm_idx, c["name"]) not in done
                ]
                if not need:
                    continue

                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                corrupted = augmenter([clean], j)[0]

                # Stage 1: detailed description from corrupted image
                description = generate_text(
                    model, processor, corrupted, DESC_PROMPT, args.desc_tokens
                )
                drec = {
                    "index": mm_idx,
                    "aug": aug_name,
                    "severity": args.severity,
                    "description": description,
                }
                dout.write(json.dumps(drec, ensure_ascii=False) + "\n")
                dout.flush()

                # Stage 2: VQA prompt with description
                prompt_desc = build_vqa_prompt_with_desc(base_prompt, description)

                # Stage 3: pure noise image + HS on both
                pure = pure_gauss_image(
                    corrupted.size,
                    args.sigma,
                    stable_seed(args.seed, "pureσ", mm_idx, aug_name, args.severity),
                )
                hs_c = prefill_hs(model, processor, corrupted, prompt_desc, layers)
                hs_p = prefill_hs(model, processor, pure, prompt_desc, layers)
                # Stage 4
                vecs = {L: (hs_c[L] - hs_p[L]).contiguous() for L in layers}

                for cfg in need:
                    if cfg["name"] == "baseline":
                        # standard VQA on corrupted, no description
                        text = free_decode(
                            model, processor, corrupted, base_prompt, args.max_new_tokens
                        )
                    elif cfg["name"] == "desc_only":
                        text = free_decode(
                            model, processor, corrupted, prompt_desc, args.max_new_tokens
                        )
                    else:
                        hooks = []
                        try:
                            hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(hk)
                            text = free_decode(
                                model,
                                processor,
                                corrupted,
                                prompt_desc,
                                args.max_new_tokens,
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
                        "sigma_pure": args.sigma,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "category": data.get("category"),
                        "l2": data.get("L2-category"),
                        "description": description,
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

                del hs_c, hs_p
                torch.cuda.empty_cache()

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
