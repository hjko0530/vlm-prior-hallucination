#!/usr/bin/env python3
"""Extract last-token head outputs (pre o_proj) under VC-style CDH prompt.

Settings per pair: CS / CF / Gauss480 / no_img.
Default: QA only. Saves float16 array [N, 4, L, H, D] + meta JSON.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_head_sim_4cond_perpair import extract_head_outputs_last  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    image_path,
    pure_gauss_image,
    resize_max,
)
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt  # noqa: E402
from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, stable_seed  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_head_vectors_vc_style_qa_n50"
SETTINGS = ("commonsense", "counterfactual", "gauss480", "no_img")
SIGMA_PURE = 480.0
MAX_SIDE = 768


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--tasks", nargs="+", default=["qa"])
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ][: args.limit]
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.out_dir / "head_vectors_last_token.npz"

    print(
        f"Extract last-token heads VC-style n={len(items)} tasks={args.tasks} "
        f"settings={SETTINGS}",
        flush=True,
    )
    print("QA prompt example:", build_prompt(items[0], "qa"), flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()

    meta = []
    chunks = []
    t0 = time.time()
    for i, item in enumerate(items):
        for task in args.tasks:
            prompt = build_prompt(item, task)
            ref = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], item["pair_id"], "commonsense")
                ).convert("RGB"),
                args.max_side,
            )
            imgs = {
                "commonsense": resize_max(
                    Image.open(
                        image_path(
                            images_root, item["subcategory"], item["pair_id"], "commonsense"
                        )
                    ).convert("RGB"),
                    args.max_side,
                ),
                "counterfactual": resize_max(
                    Image.open(
                        image_path(
                            images_root, item["subcategory"], item["pair_id"], "counterfactual"
                        )
                    ).convert("RGB"),
                    args.max_side,
                ),
                "gauss480": pure_gauss_image(
                    ref.size, sigma=args.sigma_pure, seed=stable_seed(item["pair_id"])
                ),
            }
            vecs = []
            for sname in SETTINGS:
                img = None if sname == "no_img" else imgs[sname]
                vecs.append(extract_head_outputs_last(model, processor, img, prompt))
            chunks.append(np.stack(vecs, axis=0))  # [4, L, H, D]
            meta.append(
                {
                    "pair_id": item["pair_id"],
                    "pair_name": item.get("pair_name"),
                    "category": item.get("category"),
                    "subcategory": item.get("subcategory"),
                    "task": task,
                    "prompt": prompt,
                }
            )
            print(
                f"  [{len(meta)}] {item['pair_id']} {task} "
                f"shape={chunks[-1].shape} t={time.time()-t0:.0f}s",
                flush=True,
            )

    arr = np.stack(chunks, axis=0).astype(np.float16)
    np.savez_compressed(
        out_npz,
        vectors=arr,
        meta=json.dumps(meta),
        settings=json.dumps(list(SETTINGS)),
        prompt_style="vc_style_noco_t",
        position="last_token_pre_o_proj",
    )
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n_instances": len(meta),
                "tasks": args.tasks,
                "settings": list(SETTINGS),
                "shape": list(arr.shape),
                "dtype": "float16",
                "prompt_style": "vc_style_noco_t",
                "position": "last_token_pre_o_proj",
                "out_npz": str(out_npz),
            },
            indent=2,
        )
    )
    print(f"Saved {out_npz} shape={arr.shape} in {time.time()-t0:.0f}s", flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
