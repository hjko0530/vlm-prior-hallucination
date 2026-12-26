#!/usr/bin/env python3
"""CDH: compare text→image attention under CS / CF / pure Gauss (same prompt).

Inspired by Vision-Default, Prior-Override (Lietzow et al., arXiv:2606.28273):
measure how last-token and prompt-text attention onto image tokens differs when
only the image changes (commonsense vs counterfactual vs mid-gray+Gaussian noise).

Uses Option B describe-then-answer prompt from run_cdh_bench_clear_minus_gauss_cot_100w.
Model: Qwen2.5-VL-7B, eager attention, one prefill forward per (pair, task, condition).

Metrics per layer (head-mean unless noted):
  - last_to_image: Σ_{k in image} a[last, k]
  - text_to_image: Σ_{t in prompt text} Σ_{k in image} a[t, k]
  - last_to_image_heads[H]: same sum per head at last query position
  - last_image_frac: last_to_image / Σ_k a[last, k]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    image_path,
    pure_gauss_image,
    resize_max,
)
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    stable_seed,
)

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_attn_cs_cf_gauss_desc100w"

SIGMA_PURE = 480.0
MAX_SIDE = 768
CONDITIONS = ("commonsense", "counterfactual", "gauss480")


def token_indices(model, inputs) -> tuple[torch.Tensor, torch.Tensor, int]:
    ids = inputs["input_ids"][0]
    image_token_id = int(model.config.image_token_id)
    img_idx = (ids == image_token_id).nonzero(as_tuple=True)[0]
    vis_end = int(model.config.vision_end_token_id)
    after = (ids == vis_end).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1 if after.numel() else int(img_idx[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    last_pos = int(ids.numel()) - 1
    return img_idx, text_idx, last_pos


@torch.no_grad()
def extract_attn_metrics(model, processor, image: Image.Image, prompt: str) -> dict:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    img_idx, text_idx, last_pos = token_indices(model, inputs)
    n_img = int(img_idx.numel())
    n_text = int(text_idx.numel())
    img_idx_cpu = img_idx.cpu()
    text_idx_cpu = text_idx.cpu()

    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_heads = int(tcfg.num_attention_heads)

    captured: list[torch.Tensor | None] = []

    def hook(_mod, _inp, output):
        w = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        captured.append(w[0].detach().float().cpu() if w is not None else None)

    layers = model.model.language_model.layers
    handles = [layer.self_attn.register_forward_hook(hook) for layer in layers]
    model(**inputs, use_cache=False, output_attentions=True)
    for h in handles:
        h.remove()

    nL = len(layers)
    last_to_image = np.zeros(nL, np.float32)
    text_to_image = np.zeros(nL, np.float32)
    last_image_frac = np.zeros(nL, np.float32)
    last_heads = np.zeros((nL, n_heads), np.float32)

    for L in range(nL):
        w = captured[L]
        if w is None:
            continue
        # w: [H, Q, K] on CPU float
        last_all = w[:, last_pos, :].sum(dim=-1)  # [H]
        last_img = w[:, last_pos, :][:, img_idx_cpu].sum(dim=-1)  # [H]
        last_heads[L] = last_img.numpy()
        last_to_image[L] = float(last_img.mean())
        denom = float(w[:, last_pos, :].mean(dim=0).sum())
        last_image_frac[L] = float(last_to_image[L] / max(denom, 1e-8))

        ti = w[:, text_idx_cpu][:, :, img_idx_cpu]  # [H, T, I]
        text_to_image[L] = float(ti.mean(dim=(0, 1, 2)))

    return {
        "n_img": n_img,
        "n_text": n_text,
        "last_to_image": last_to_image.tolist(),
        "text_to_image": text_to_image.tolist(),
        "last_image_frac": last_image_frac.tolist(),
        "last_to_image_heads": last_heads.tolist(),
    }


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["pair_id"], r["task"], r["condition"]))
    return done


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    nL = len(rows[0]["last_to_image"])
    nH = len(rows[0]["last_to_image_heads"][0])
    out: dict = {"n_rows": len(rows), "by_condition": {}, "paired": {}}

    by_cond: dict[str, list] = {c: [] for c in CONDITIONS}
    for r in rows:
        by_cond[r["condition"]].append(r)

    for cond, rs in by_cond.items():
        if not rs:
            continue
        last = np.stack([r["last_to_image"] for r in rs])
        txt = np.stack([r["text_to_image"] for r in rs])
        frac = np.stack([r["last_image_frac"] for r in rs])
        out["by_condition"][cond] = {
            "n": len(rs),
            "last_to_image_mean": last.mean(0).round(6).tolist(),
            "text_to_image_mean": txt.mean(0).round(6).tolist(),
            "last_image_frac_mean": frac.mean(0).round(6).tolist(),
        }

    # pair CS vs CF vs Gauss on same (pair_id, task)
    keyed = {}
    for r in rows:
        keyed[(r["pair_id"], r["task"], r["condition"])] = r

    pairs = sorted({(r["pair_id"], r["task"]) for r in rows})
    cs_cf_l2 = []
    cs_g_l2 = []
    cf_g_l2 = []
    head_cs_cf = np.zeros((len(pairs), nL, nH), np.float32)

    for i, key in enumerate(pairs):
        if not all((key[0], key[1], c) in keyed for c in CONDITIONS):
            continue
        cs = np.array(keyed[(key[0], key[1], "commonsense")]["last_to_image"])
        cf = np.array(keyed[(key[0], key[1], "counterfactual")]["last_to_image"])
        gz = np.array(keyed[(key[0], key[1], "gauss480")]["last_to_image"])
        cs_cf_l2.append(float(np.linalg.norm(cs - cf)))
        cs_g_l2.append(float(np.linalg.norm(cs - gz)))
        cf_g_l2.append(float(np.linalg.norm(cf - gz)))
        h_cs = np.array(keyed[(key[0], key[1], "commonsense")]["last_to_image_heads"])
        h_cf = np.array(keyed[(key[0], key[1], "counterfactual")]["last_to_image_heads"])
        head_cs_cf[i] = h_cf - h_cs

    if cs_cf_l2:
        out["paired"] = {
            "n_pairs": len(cs_cf_l2),
            "last_to_image_l2_mean": {
                "cs_minus_cf": round(float(np.mean(cs_cf_l2)), 6),
                "cs_minus_gauss": round(float(np.mean(cs_g_l2)), 6),
                "cf_minus_gauss": round(float(np.mean(cf_g_l2)), 6),
            },
            "head_cs_cf_abs_mean": np.abs(head_cs_cf).mean(0).round(6).tolist(),
        }

    # second-half layers (paper: prior heads in latter half) — 1-indexed L15-28 → idx 14-27
    if cs_cf_l2:
        half = slice(14, 28)
        out["paired"]["second_half_last_to_image_l2_mean"] = {
            "cs_minus_cf": round(
                float(np.mean([np.linalg.norm(
                    np.array(keyed[(k[0], k[1], "commonsense")]["last_to_image"])[14:28]
                    - np.array(keyed[(k[0], k[1], "counterfactual")]["last_to_image"])[14:28]
                ) for k in pairs if all((k[0], k[1], c) in keyed for c in CONDITIONS)])),
                6,
            ),
        }
    return out


def plot_summary(rows: list[dict], out_dir: Path):
    if not rows:
        return
    s = summarize(rows)
    nL = len(rows[0]["last_to_image"])
    layers = np.arange(nL)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for cond, color in [
        ("commonsense", "#1f77b4"),
        ("counterfactual", "#d62728"),
        ("gauss480", "#9467bd"),
    ]:
        m = s["by_condition"].get(cond)
        if not m:
            continue
        y = np.array(m["last_to_image_mean"])
        axes[0].plot(layers, y, label=cond, color=color, lw=1.5)
        axes[1].plot(layers, np.array(m["text_to_image_mean"]), label=cond, color=color, lw=1.5)
        axes[2].plot(layers, np.array(m["last_image_frac_mean"]), label=cond, color=color, lw=1.5)
    for ax, title in zip(
        axes,
        [
            "Last token → image (head-mean mass)",
            "All prompt text → image (head-mean mass)",
            "Last-token image mass / mean key mass",
        ],
    ):
        ax.axvspan(14, 27, color="0.9", alpha=0.35, label="L15–28 (paper prior band)")
        ax.set_xlabel("Layer (0-index)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.25)
    fig.suptitle(
        "CDH attention: CS vs CF vs Gauss480 (same Option B prompt)\n"
        "cf. Vision-Default, Prior-Override (arXiv:2606.28273)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "layer_profiles.png", dpi=150)
    plt.close(fig)

    paired = s.get("paired", {})
    if "head_cs_cf_abs_mean" in paired:
        hm = np.array(paired["head_cs_cf_abs_mean"])
        fig, ax = plt.subplots(figsize=(10, 5))
        im = ax.imshow(hm[14:28], aspect="auto", cmap="magma", interpolation="nearest")
        ax.set_yticks(range(14))
        ax.set_yticklabels([str(i) for i in range(14, 28)])
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_title("|CF − CS| last-token→image mass (mean over pairs), L15–28")
        fig.colorbar(im, ax=ax, fraction=0.02)
        fig.tight_layout()
        fig.savefig(out_dir / "head_cs_cf_diff_L15_28.png", dpi=150)
        plt.close(fig)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "attn_results.jsonl"
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "Same Option B prompt; prefill attention CS vs CF vs pure Gauss480. "
                    "Inspired by arXiv:2606.28273 (vision-default / prior-override)."
                ),
                "paper": "https://arxiv.org/abs/2606.28273",
                "model": str(args.model_path),
                "prompt": "cot_desc100w (build_prompt)",
                "conditions": list(CONDITIONS),
                "sigma_pure": args.sigma_pure,
                "tasks": args.tasks,
                "n_pairs": len(items),
            },
            indent=2,
        )
    )

    print(f"CDH attn CS/CF/Gauss n={len(items)} tasks={args.tasks}", flush=True)
    print("Loading model (eager attn)...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()

    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)
    t0 = time.time()
    n_run = 0

    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                for cond in CONDITIONS:
                    if (pair_id, task, cond) in done:
                        continue

                    img_path = image_path(
                        images_root, item["subcategory"], pair_id, "commonsense"
                    )
                    ref = resize_max(Image.open(img_path).convert("RGB"), args.max_side)
                    if cond == "gauss480":
                        image = pure_gauss_image(
                            ref.size,
                            args.sigma_pure,
                            stable_seed(args.seed, "attn_gauss", pair_id, task),
                        )
                    else:
                        pth = image_path(
                            images_root, item["subcategory"], pair_id, cond
                        )
                        image = resize_max(Image.open(pth).convert("RGB"), args.max_side)

                    metrics = extract_attn_metrics(model, processor, image, prompt)
                    rec = {
                        "pair_id": pair_id,
                        "pair_name": item.get("pair_name"),
                        "category": item["category"],
                        "subcategory": item["subcategory"],
                        "task": task,
                        "condition": cond,
                        "prompt_len_chars": len(prompt),
                        **metrics,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((pair_id, task, cond))
                    n_run += 1
                    torch.cuda.empty_cache()

            if (i + 1) % 10 == 0 or i == 0:
                rows = [
                    json.loads(l)
                    for l in jsonl.read_text().splitlines()
                    if l.strip()
                ]
                summary = summarize(rows)
                (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
                plot_summary(rows, args.out_dir)
                dt = time.time() - t0
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} {n_run/max(dt,1):.2f}/s",
                    flush=True,
                )
                if summary.get("paired"):
                    print(
                        "  L2 last→image:",
                        summary["paired"].get("last_to_image_l2_mean"),
                        flush=True,
                    )

    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    summary = summarize(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_summary(rows, args.out_dir)
    print("\n=== FINAL ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
