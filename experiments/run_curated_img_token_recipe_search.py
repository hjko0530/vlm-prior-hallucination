#!/usr/bin/env python3
"""Image-token residual recipe search on curated clear_ok→corrupt_fail.

v_i = h(corrupt)_i − h(corrupt+σ)_i at every image token; MeanAdd at those
positions. Sweep mid→late layers × gammas; pick best by concept accuracy.

Uses saved corrupt images + prompts from
  infer_test/datasets/mmbench_clear_ok_corrupt_fail/
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    get_layers,
    load_model,
    stable_seed,
)
from run_vlm_robustbench_reason50_img_token_steer_swap import (  # noqa: E402
    ImageTokenMeanAddHook,
    free_decode_img_steer,
    prefill_hs_image_tokens,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    dump,
    free_decode,
)
from evaluate import extract_answer_letter  # noqa: E402

DATASET = HERE / "datasets" / "mmbench_clear_ok_corrupt_fail"
OUT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_clear_ok_corrupt_fail_img_token_search"
)

# mid → late (recipe layer index = attach layers[L-1])
LAYERS = [14, 16, 18, 20, 22, 24, 26, 27, 28]
GAMMAS = [1.0, 2.0, 3.0, 5.0, 7.0]
SIGMA = 160.0


def load_samples():
    rows = []
    with (DATASET / "samples.jsonl").open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize(jsonl: Path, configs: list[dict]) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)

    base = by.get("baseline", [])
    base_acc = (
        sum(r["concept_correct"] for r in base) / len(base) if base else None
    )
    table = []
    for cfg in configs:
        name = cfg["name"]
        rs = by.get(name, [])
        if not rs:
            continue
        n = len(rs)
        c_acc = sum(r["concept_correct"] for r in rs) / n
        l_acc = sum(r["correct"] for r in rs) / n
        table.append(
            {
                "config": name,
                "mode": cfg.get("mode"),
                "layer": cfg.get("layer"),
                "gamma": cfg.get("gamma"),
                "n": n,
                "letter_acc": round(l_acc, 4),
                "concept_acc": round(c_acc, 4),
                "delta_concept": round(c_acc - base_acc, 4) if base_acc is not None else None,
                "n_concept_ok": sum(r["concept_correct"] for r in rs),
            }
        )
    table.sort(key=lambda x: (x["concept_acc"], x["letter_acc"]), reverse=True)
    best = next((t for t in table if t["config"] != "baseline"), None)
    return {
        "n_rows": len(rows),
        "baseline_concept_acc": round(base_acc, 4) if base_acc is not None else None,
        "baseline_n": len(base),
        "ranked": table,
        "best": best,
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    p.add_argument("--gammas", nargs="+", type=float, default=GAMMAS)
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--out_dir", type=Path, default=OUT)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    samples = load_samples()
    configs = [{"name": "baseline", "mode": "baseline", "layer": None, "gamma": 0.0}]
    for L in args.layers:
        for g in args.gammas:
            configs.append(
                {
                    "name": f"img_tokens|L{L}|g{g:g}|σ{int(args.sigma)}",
                    "mode": "img_tokens",
                    "layer": L,
                    "gamma": g,
                }
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    done = set()
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                done.add((r["sample_id"], r["config"]))

    dump(
        args.out_dir / "run_config.json",
        {
            "dataset": str(DATASET),
            "n_samples": len(samples),
            "vector": "v_i=h(corrupt)_i - h(corrupt+σ)_i on image tokens; apply at those positions",
            "layers": args.layers,
            "gammas": args.gammas,
            "sigma": args.sigma,
            "n_configs": len(configs),
            "metric": "concept_acc on curated clear_ok→corrupt_fail samples",
        },
    )

    print(
        f"search n_samples={len(samples)} layers={args.layers} gammas={args.gammas} "
        f"n_cfg={len(configs)} resume={len(done)}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    for L in args.layers:
        if L < 1 or L > n_layers:
            raise SystemExit(f"layer {L} out of range 1..{n_layers}")

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, sample in enumerate(samples):
            sid = sample["sample_id"]
            need = [c for c in configs if (sid, c["name"]) not in done]
            if not need:
                continue

            corrupt = Image.open(DATASET / sample["corrupt_image"]).convert("RGB")
            prompt = sample["prompt"]
            options = {k: v for k, v in sample["options"].items() if v}
            answer = sample["answer_letter"]
            gt_text = sample["gt_text"]

            need_steer = [c for c in need if c["mode"] == "img_tokens"]
            layers_needed = sorted({int(c["layer"]) for c in need_steer})
            vecs_by_L = {}
            img_pos = None
            if layers_needed:
                hs_n, img_pos, _ = prefill_hs_image_tokens(
                    model, processor, corrupt, prompt, layers_needed
                )
                corrupt_plus = add_image_gaussian_noise(
                    corrupt,
                    float(args.sigma),
                    stable_seed(0, "extraσ", sid, int(args.sigma)),
                )
                hs_np, pos2, _ = prefill_hs_image_tokens(
                    model, processor, corrupt_plus, prompt, layers_needed
                )
                if pos2.numel() != img_pos.numel() or not torch.equal(pos2, img_pos):
                    raise RuntimeError(f"img token pos mismatch on {sid}")
                for L in layers_needed:
                    vecs_by_L[L] = (hs_n[L] - hs_np[L]).contiguous()
                del hs_n, hs_np

            for cfg in need:
                if cfg["mode"] == "baseline":
                    raw = free_decode(model, processor, corrupt, prompt, 16)
                else:
                    L = int(cfg["layer"])
                    raw = free_decode_img_steer(
                        model,
                        processor,
                        corrupt,
                        prompt,
                        layer_modules,
                        L,
                        cfg["gamma"],
                        vecs_by_L[L],
                        img_pos,
                        16,
                    )
                pred = extract_answer_letter(raw)
                pred_text = options.get(pred, "") if pred else ""
                rec = {
                    "sample_id": sid,
                    "index": sample["mmbench_index"],
                    "variant": sample["variant"],
                    "aug": sample["aug"],
                    "severity": sample["severity"],
                    "config": cfg["name"],
                    "mode": cfg["mode"],
                    "layer": cfg.get("layer"),
                    "gamma": cfg.get("gamma"),
                    "answer": answer,
                    "gt_text": gt_text,
                    "pred": pred,
                    "pred_text": pred_text,
                    "correct": bool(pred == answer),
                    "concept_correct": bool(pred_text == gt_text and pred_text != ""),
                    "raw": raw,
                    "n_img_tokens": int(img_pos.numel()) if img_pos is not None else None,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done.add((sid, cfg["name"]))
                n_run += 1

            del vecs_by_L
            torch.cuda.empty_cache()

            if (i + 1) % 5 == 0 or i == 0:
                elapsed = time.time() - t0
                print(
                    f"  sample {i+1}/{len(samples)} ran={n_run} "
                    f"{n_run/max(elapsed,1e-6):.2f} cfg/s last={sid}",
                    flush=True,
                )
                summary = summarize(jsonl, configs)
                dump(args.out_dir / "summary.json", summary)
                if summary.get("best"):
                    b = summary["best"]
                    print(
                        f"    interim best {b['config']} concept={b['concept_acc']:.3f} "
                        f"Δ={b['delta_concept']:+.3f} (base={summary['baseline_concept_acc']})",
                        flush=True,
                    )

    summary = summarize(jsonl, configs)
    dump(args.out_dir / "summary.json", summary)

    print("\n=== RANKED (concept_acc) ===", flush=True)
    for row in summary["ranked"][:20]:
        print(
            f"  {row['config']:36s} concept={row['concept_acc']:.3f} "
            f"letter={row['letter_acc']:.3f} Δ={row['delta_concept']:+.3f} "
            f"ok={row['n_concept_ok']}/{row['n']}",
            flush=True,
        )
    print("\nBEST:", json.dumps(summary.get("best"), indent=2), flush=True)
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
