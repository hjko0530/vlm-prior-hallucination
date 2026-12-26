#!/usr/bin/env python3
"""CDH-Bench: v = h(clear) − h(pureGauss), decode on the *clear* image.

Last-token MeanAdd at L27, γ=2.0 (same hook as Visual-Counterfact / prior CDH run).
pureGauss = mid-gray + N(0, 480).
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

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    get_layers,
    load_model,
    stable_seed,
)
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    build_prompt,
    free_decode,
    get_gt,
    image_path,
    prefill_last_hs,
    pure_gauss_image,
    resize_max,
    score,
    summarize,
)

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_clear_minus_gauss_L27_g2_s480"

LAYER = 27
GAMMA = 2.0
SIGMA_PURE = 480.0
MAX_SIDE = 768


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["pair_id"], r["side"], r["task"], r["config"]))
    return done


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--layer", type=int, default=LAYER)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    steer_name = f"clear_v|L{args.layer}|g{args.gamma:g}|σ{int(args.sigma_pure)}"
    configs = ["baseline_clear", steer_name]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "v = h(clear) − h(pureGauss σ_pure); MeanAdd last-token at L; "
                    "decode on clear image"
                ),
                "model": str(args.model_path),
                "layer": args.layer,
                "gamma": args.gamma,
                "sigma_pure": args.sigma_pure,
                "decode_image": "clear",
                "tasks": args.tasks,
                "n_pairs": len(items),
                "configs": configs,
            },
            indent=2,
        )
    )

    print(
        f"CDH clear−gauss n={len(items)} L={args.layer} g={args.gamma} "
        f"σ_pure={args.sigma_pure} tasks={args.tasks}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    if args.layer < 1 or args.layer > n_layers:
        raise RuntimeError(f"layer {args.layer} out of range 1..{n_layers}")

    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                for side in ("commonsense", "counterfactual"):
                    gt = get_gt(item, task, side)
                    need = [
                        c
                        for c in configs
                        if (pair_id, side, task, c) not in done
                    ]
                    if not need:
                        continue

                    img_path = image_path(
                        images_root, item["subcategory"], pair_id, side
                    )
                    clean = resize_max(
                        Image.open(img_path).convert("RGB"), args.max_side
                    )
                    pure = pure_gauss_image(
                        clean.size,
                        args.sigma_pure,
                        stable_seed(
                            args.seed, "cdh_clear", pair_id, side, task, "pure"
                        ),
                    )

                    vec = None
                    if steer_name in need:
                        h_c = prefill_last_hs(
                            model, processor, clean, prompt, args.layer
                        )
                        h_p = prefill_last_hs(
                            model, processor, pure, prompt, args.layer
                        )
                        vec = (h_c - h_p).contiguous()

                    for cfg in need:
                        if cfg == "baseline_clear":
                            text = free_decode(
                                model, processor, clean, prompt, args.max_new_tokens
                            )
                        else:
                            hooks = []
                            try:
                                hk = MeanAddHook(vec, args.gamma)
                                hk.attach(layer_modules[args.layer - 1])
                                hooks.append(hk)
                                text = free_decode(
                                    model,
                                    processor,
                                    clean,
                                    prompt,
                                    args.max_new_tokens,
                                )
                            finally:
                                for h in hooks:
                                    h.detach()

                        pred, ok = score(text, gt, task)
                        rec = {
                            "pair_id": pair_id,
                            "pair_name": item.get("pair_name"),
                            "category": item["category"],
                            "subcategory": item["subcategory"],
                            "side": side,
                            "task": task,
                            "config": cfg,
                            "layer": args.layer if cfg == steer_name else None,
                            "gamma": args.gamma if cfg == steer_name else 0.0,
                            "sigma": 0,
                            "sigma_pure": int(args.sigma_pure),
                            "image_used": "clear",
                            "gt": gt,
                            "pred": pred,
                            "correct": ok,
                            "response": text,
                            "vnorm": float(vec.norm()) if vec is not None else None,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done.add((pair_id, side, task, cfg))
                        n_run += 1

                    if vec is not None:
                        del vec
                    torch.cuda.empty_cache()

            if (i + 1) % 10 == 0 or i == 0:
                dt = time.time() - t0
                summary = summarize(jsonl)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} {n_run/max(dt,1):.2f}/s",
                    flush=True,
                )
                for k in [f"baseline_clear|mc", f"{steer_name}|mc"]:
                    m = summary["by_config_task"].get(k)
                    if m:
                        print(
                            f"  {k}: CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
                            f"gap={m['gap_cs_minus_cf']:+.3f} CCR={m['ccr']:.3f}",
                            flush=True,
                        )

    summary = summarize(jsonl)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL ===", flush=True)
    for k, m in sorted(summary["by_config_task"].items()):
        if m:
            print(
                f"{k:55s} CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
                f"gap={m['gap_cs_minus_cf']:+.3f} CCR={m['ccr']:.3f} "
                f"acc={m['overall_acc']:.3f} n={m['n']}",
                flush=True,
            )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
