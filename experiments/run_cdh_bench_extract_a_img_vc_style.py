#!/usr/bin/env python3
"""Per-head A_img = last-token attention mass on image keys.

For each (pair, task, setting) under VC-style no-CoT prompt:
  A_img[L,H] = sum_{j in image_tokens} a_{last, j}^{(L,H)}

Settings with an image: CS / CF / Gauss480.
no_img: A_img = 0 (no image keys).

Saves:
  attn_a_img.jsonl  — one row per (pair, task, setting)
  a_img_heads.npz   — float16 [N, 3, L, H] for image settings only + meta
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

from run_cdh_bench_attn_cs_cf_gauss import token_indices  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    image_path,
    pure_gauss_image,
    resize_max,
)
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    stable_seed,
)

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_a_img_vc_style_qa_n50"
IMAGE_SETTINGS = ("commonsense", "counterfactual", "gauss480")
ALL_SETTINGS = IMAGE_SETTINGS + ("no_img",)
SIGMA_PURE = 480.0
MAX_SIDE = 768


@torch.no_grad()
def extract_a_img(model, processor, image: Image.Image | None, prompt: str) -> dict:
    """Return last_to_image_heads [L,H] and metadata."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_heads = int(tcfg.num_attention_heads)
    layers = model.model.language_model.layers
    nL = len(layers)

    if image is None:
        return {
            "n_img": 0,
            "n_text": int(inputs["input_ids"].shape[1]),
            "last_to_image_heads": np.zeros((nL, n_heads), np.float32),
            "last_to_image_mean": np.zeros(nL, np.float32),
        }

    img_idx, text_idx, last_pos = token_indices(model, inputs)
    img_idx_cpu = img_idx.cpu()
    captured: list = []

    def hook(_mod, _inp, output):
        w = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        captured.append(w[0].detach().float().cpu() if w is not None else None)

    handles = [layer.self_attn.register_forward_hook(hook) for layer in layers]
    model(**inputs, use_cache=False, output_attentions=True)
    for h in handles:
        h.remove()

    last_heads = np.zeros((nL, n_heads), np.float32)
    last_mean = np.zeros(nL, np.float32)
    for L in range(nL):
        w = captured[L]
        if w is None:
            continue
        last_img = w[:, last_pos, :][:, img_idx_cpu].sum(dim=-1)  # [H]
        last_heads[L] = last_img.numpy()
        last_mean[L] = float(last_img.mean())

    return {
        "n_img": int(img_idx.numel()),
        "n_text": int(text_idx.numel()),
        "last_to_image_heads": last_heads,
        "last_to_image_mean": last_mean,
    }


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
    jsonl = args.out_dir / "attn_a_img.jsonl"

    print(
        f"A_img extract VC-style n={len(items)} tasks={args.tasks} "
        f"settings={ALL_SETTINGS}",
        flush=True,
    )
    print("A_img[L,H] = sum_j∈image a[last,j] at last prompt token", flush=True)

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
    img_chunks = []  # only 3 image settings
    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for item in items:
            pid = item["pair_id"]
            ref = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], pid, "commonsense")
                ).convert("RGB"),
                args.max_side,
            )
            imgs = {
                "commonsense": resize_max(
                    Image.open(
                        image_path(images_root, item["subcategory"], pid, "commonsense")
                    ).convert("RGB"),
                    args.max_side,
                ),
                "counterfactual": resize_max(
                    Image.open(
                        image_path(images_root, item["subcategory"], pid, "counterfactual")
                    ).convert("RGB"),
                    args.max_side,
                ),
                "gauss480": pure_gauss_image(
                    ref.size, sigma=args.sigma_pure, seed=stable_seed(pid)
                ),
                "no_img": None,
            }
            for task in args.tasks:
                prompt = build_prompt(item, task)
                setting_mats = []
                for sname in ALL_SETTINGS:
                    m = extract_a_img(model, processor, imgs[sname], prompt)
                    heads = np.asarray(m["last_to_image_heads"], dtype=np.float32)
                    if sname in IMAGE_SETTINGS:
                        setting_mats.append(heads)
                    rec = {
                        "pair_id": pid,
                        "pair_name": item.get("pair_name"),
                        "category": item.get("category"),
                        "task": task,
                        "setting": sname,
                        "n_img": m["n_img"],
                        "n_text": m["n_text"],
                        "last_to_image_mean": np.asarray(m["last_to_image_mean"]).tolist(),
                        "last_to_image_heads": heads.tolist(),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)
                    print(
                        f"  {pid} {task} {sname:16s} n_img={m['n_img']} "
                        f"meanA={float(np.mean(heads)):.4f} "
                        f"maxA={float(np.max(heads)):.4f} t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                img_chunks.append(np.stack(setting_mats, axis=0))  # [3,L,H]
                meta.append({"pair_id": pid, "task": task})

    arr = np.stack(img_chunks, axis=0).astype(np.float16)
    np.savez_compressed(
        args.out_dir / "a_img_heads.npz",
        a_img=arr,
        meta=json.dumps(meta),
        settings=json.dumps(list(IMAGE_SETTINGS)),
        note="A_img[L,H]=sum over image keys of last-token attention; no_img omitted (all zero)",
    )

    # quick summary: mean A_img by setting, top heads by mean A_img on CS
    summarize(rows, args.out_dir)
    print(f"Saved {args.out_dir} shape_image_settings={arr.shape}", flush=True)
    print("DONE", args.out_dir, flush=True)


def summarize(rows: list[dict], out_dir: Path) -> None:
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        by[r["setting"]].append(np.array(r["last_to_image_heads"], dtype=np.float64))

    summary = {"metric": "A_img = sum_j in image a[last,j] per head", "by_setting": {}}
    for setting, mats in by.items():
        stack = np.stack(mats, axis=0)  # [N,L,H]
        mean = stack.mean(axis=0)
        summary["by_setting"][setting] = {
            "n": len(mats),
            "global_mean": float(mean.mean()),
            "global_max": float(mean.max()),
            "top10_heads": [],
        }
        flat = mean.reshape(-1)
        nH = mean.shape[1]
        for fi in np.argsort(flat)[::-1][:10]:
            L, h = divmod(int(fi), nH)
            summary["by_setting"][setting]["top10_heads"].append(
                {"head": f"L{L}H{h}", "mean_A_img": float(flat[fi])}
            )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Mean A_img by setting (top-5 heads) ===", flush=True)
    for setting, d in summary["by_setting"].items():
        tops = ", ".join(f"{x['head']}={x['mean_A_img']:.3f}" for x in d["top10_heads"][:5])
        print(f"  {setting:16s}  global_mean={d['global_mean']:.4f}  top: {tops}", flush=True)


if __name__ == "__main__":
    main()
