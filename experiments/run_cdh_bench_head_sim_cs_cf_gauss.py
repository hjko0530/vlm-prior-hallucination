#!/usr/bin/env python3
"""Find candidate prior vs vision heads via cross-condition head-output similarity.

Same Option B prompt; three images per pair: CS clear, CF clear, pure Gauss480.
Extract each attention head's output vector z_h at the last token (input to o_proj),
then compare cosine similarity across pairs:

  sim_cs_cf, sim_cs_gauss, sim_cf_gauss  (mean over pairs, per layer/head)

Heuristic labels (exploratory, not causal like arXiv:2606.28273 patching):
  prior_like  — high CS–Gauss sim, low CS–CF sim (prompt/prior stream, blind to CF flip)
  vision_like — high CS–CF sim, lower CS–Gauss (both real images, same prompt)

Default: 50 CDH pairs, QA task, Qwen2.5-VL-7B eager.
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

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_head_sim_cs_cf_gauss_n50_desc100w"

SIGMA_PURE = 480.0
MAX_SIDE = 768
CONDITIONS = ("commonsense", "counterfactual", "gauss480")


def last_token_pos(model, inputs) -> int:
    return int(inputs["input_ids"].shape[1]) - 1


@torch.no_grad()
def extract_head_outputs_last(
    model, processor, image: Image.Image, prompt: str
) -> np.ndarray:
    """Return [n_layers, n_heads, head_dim] head outputs at last token (pre o_proj)."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    last_pos = last_token_pos(model, inputs)
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_heads = int(tcfg.num_attention_heads)
    head_dim = int(tcfg.hidden_size) // n_heads
    layers = model.model.language_model.layers
    nL = len(layers)
    out = np.zeros((nL, n_heads, head_dim), np.float32)

    def make_hook(L: int):
        def pre_hook(_mod, inp):
            x = inp[0][0, last_pos].detach().float().cpu().view(n_heads, head_dim)
            out[L] = x.numpy()

        return pre_hook

    handles = [
        layers[L].self_attn.o_proj.register_forward_pre_hook(make_hook(L)) for L in range(nL)
    ]
    model(**inputs, use_cache=False)
    for h in handles:
        h.remove()
    return out


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine sim per (layer, head) between two [L,H,D] tensors."""
    dot = (a * b).sum(-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return dot / np.clip(na * nb, 1e-8, None)


def plot_heatmaps(summary: dict, out_dir: Path, nL: int, nH: int):
    keys = [
        ("sim_cs_cf_mean", "CS vs CF (same prompt, real images)"),
        ("sim_cs_gauss_mean", "CS vs Gauss480"),
        ("sim_cf_gauss_mean", "CF vs Gauss480"),
        ("prior_score_mean", "prior_like score: cos(CS,Gauss) − cos(CS,CF)"),
        ("vision_score_mean", "vision_like score: cos(CS,CF) − cos(CS,Gauss)"),
    ]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4.5))
    for ax, (k, title) in zip(axes, keys):
        m = np.array(summary[k]).reshape(nL, nH)
        im = ax.imshow(m, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1 if "sim" in k else None)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(
        "Head-output cosine similarity (last token, pre o_proj)\n"
        f"n_pairs={summary['n_pairs']} task={summary['task']}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "head_sim_heatmaps.png", dpi=150)
    plt.close(fig)

    # scatter: each head as point
    cs_cf = np.array(summary["sim_cs_cf_mean"])
    cs_g = np.array(summary["sim_cs_gauss_mean"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(cs_g, cs_cf, s=8, alpha=0.5, c=np.arange(len(cs_cf)), cmap="viridis")
    ax.set_xlabel("mean cos(CS, Gauss)")
    ax.set_ylabel("mean cos(CS, CF)")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_title("Each head: prior-like ← high CS–Gauss, low CS–CF\nvision-like → high CS–CF")
    fig.tight_layout()
    fig.savefig(out_dir / "head_sim_scatter_csGauss_vs_csCf.png", dpi=150)
    plt.close(fig)


def top_heads(summary: dict, key: str, n: int = 15, largest: bool = True) -> list:
    vals = np.array(summary[key])
    idx = np.argsort(vals)
    if largest:
        idx = idx[::-1]
    nL, nH = summary["n_layers"], summary["n_heads"]
    out = []
    for flat_i in idx[:n]:
        L, h = divmod(int(flat_i), nH)
        out.append({"layer": L, "head": h, "value": float(vals[flat_i])})
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tasks", nargs="+", default=["qa"])
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    task = args.tasks[0] if len(args.tasks) == 1 else "+".join(args.tasks)

    print(f"Head sim CS/CF/Gauss n={len(items)} task={task}", flush=True)
    print("Loading model...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nL = len(model.model.language_model.layers)
    nH = int(tcfg.num_attention_heads)
    head_dim = int(tcfg.hidden_size) // nH

    # accumulate per-pair similarities
    sim_cs_cf = []
    sim_cs_g = []
    sim_cf_g = []
    norm_cs = []
    norm_cf = []
    norm_g = []

    t0 = time.time()
    jsonl = args.out_dir / "pair_head_sims.jsonl"
    with jsonl.open("w") as fout:
        for i, item in enumerate(items):
            for t in args.tasks:
                prompt = build_prompt(item, t)
                ref_path = image_path(
                    images_root, item["subcategory"], item["pair_id"], "commonsense"
                )
                ref = resize_max(Image.open(ref_path).convert("RGB"), args.max_side)
                imgs = {
                    "commonsense": resize_max(
                        Image.open(
                            image_path(
                                images_root,
                                item["subcategory"],
                                item["pair_id"],
                                "commonsense",
                            )
                        ).convert("RGB"),
                        args.max_side,
                    ),
                    "counterfactual": resize_max(
                        Image.open(
                            image_path(
                                images_root,
                                item["subcategory"],
                                item["pair_id"],
                                "counterfactual",
                            )
                        ).convert("RGB"),
                        args.max_side,
                    ),
                    "gauss480": pure_gauss_image(
                        ref.size,
                        args.sigma_pure,
                        stable_seed(args.seed, "head_sim", item["pair_id"], t),
                    ),
                }
                h = {
                    c: extract_head_outputs_last(model, processor, imgs[c], prompt)
                    for c in CONDITIONS
                }
                s_cf = cosine_rows(h["commonsense"], h["counterfactual"])
                s_cg = cosine_rows(h["commonsense"], h["gauss480"])
                s_fg = cosine_rows(h["counterfactual"], h["gauss480"])
                sim_cs_cf.append(s_cf)
                sim_cs_g.append(s_cg)
                sim_cf_g.append(s_fg)
                norm_cs.append(np.linalg.norm(h["commonsense"], axis=-1))
                norm_cf.append(np.linalg.norm(h["counterfactual"], axis=-1))
                norm_g.append(np.linalg.norm(h["gauss480"], axis=-1))

                rec = {
                    "pair_id": item["pair_id"],
                    "category": item["category"],
                    "task": t,
                    "sim_cs_cf_mean": float(s_cf.mean()),
                    "sim_cs_gauss_mean": float(s_cg.mean()),
                    "sim_cf_gauss_mean": float(s_fg.mean()),
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                torch.cuda.empty_cache()

            if (i + 1) % 10 == 0:
                print(f"  pair {i+1}/{len(items)} elapsed={time.time()-t0:.0f}s", flush=True)

    sim_cs_cf_m = np.mean(sim_cs_cf, axis=0).reshape(-1)
    sim_cs_g_m = np.mean(sim_cs_g, axis=0).reshape(-1)
    sim_cf_g_m = np.mean(sim_cf_g, axis=0).reshape(-1)
    prior_score = sim_cs_g_m - sim_cs_cf_m
    vision_score = sim_cs_cf_m - sim_cs_g_m

    summary = {
        "protocol": (
            "Last-token head outputs (pre o_proj) cosine similarity across CS/CF/Gauss480 "
            "with same Option B prompt. Exploratory correlate; not causal patching."
        ),
        "paper_reference": "https://arxiv.org/abs/2606.28273",
        "n_pairs": len(items),
        "task": task,
        "n_layers": nL,
        "n_heads": nH,
        "head_dim": head_dim,
        "sim_cs_cf_mean": sim_cs_cf_m.tolist(),
        "sim_cs_gauss_mean": sim_cs_g_m.tolist(),
        "sim_cf_gauss_mean": sim_cf_g_m.tolist(),
        "prior_score_mean": prior_score.tolist(),
        "vision_score_mean": vision_score.tolist(),
        "norm_cs_mean": np.mean(norm_cs, axis=0).reshape(-1).tolist(),
        "norm_cf_mean": np.mean(norm_cf, axis=0).reshape(-1).tolist(),
        "norm_gauss_mean": np.mean(norm_g, axis=0).reshape(-1).tolist(),
        "top_prior_like": top_heads(
            {"prior_score_mean": prior_score.tolist(), "n_layers": nL, "n_heads": nH},
            "prior_score_mean",
            20,
        ),
        "top_vision_like": top_heads(
            {"vision_score_mean": vision_score.tolist(), "n_layers": nL, "n_heads": nH},
            "vision_score_mean",
            20,
        ),
        "top_cs_cf_sim": top_heads(
            {"sim_cs_cf_mean": sim_cs_cf_m.tolist(), "n_layers": nL, "n_heads": nH},
            "sim_cs_cf_mean",
            20,
        ),
        "top_cs_gauss_sim": top_heads(
            {"sim_cs_gauss_mean": sim_cs_g_m.tolist(), "n_layers": nL, "n_heads": nH},
            "sim_cs_gauss_mean",
            20,
        ),
        "second_half_prior_top10": sorted(
            [h for h in top_heads(
                {"prior_score_mean": prior_score.tolist(), "n_layers": nL, "n_heads": nH},
                "prior_score_mean",
                100,
            ) if h["layer"] >= nL // 2],
            key=lambda x: -x["value"],
        )[:10],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_heatmaps(summary, args.out_dir, nL, nH)

    print("\n=== TOP prior_like (cos CS,Gauss − cos CS,CF) ===", flush=True)
    for h in summary["top_prior_like"][:10]:
        print(f"  L{h['layer']}H{h['head']}  score={h['value']:.4f}", flush=True)
    print("\n=== TOP vision_like (cos CS,CF − cos CS,Gauss) ===", flush=True)
    for h in summary["top_vision_like"][:10]:
        print(f"  L{h['layer']}H{h['head']}  score={h['value']:.4f}", flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
