#!/usr/bin/env python3
"""Per-pair, per-task head-output cosine similarity: CS / CF / Gauss480 / no_img.

Stores full [layer, head] sim matrices per (pair, task) — no averaging across pairs.
Then scans for three head families (per pair-task, ranked by score):

  blind_prior   — high no_img↔Gauss, low vs CS and CF
  visual_noise  — high CS↔CF↔Gauss mutual sim, low vs no_img
  vision_real   — high CS↔CF, low vs Gauss and no_img

Summaries count how often each head ranks in top-K per pattern (task-stratified).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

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

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w"

SIGMA_PURE = 480.0
MAX_SIDE = 768
IMAGECONDS = ("commonsense", "counterfactual", "gauss480")


def last_token_pos(model, inputs) -> int:
    return int(inputs["input_ids"].shape[1]) - 1


@torch.no_grad()
def extract_head_outputs_last(
    model, processor, image: Optional[Image.Image], prompt: str
) -> np.ndarray:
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
        layers[L].self_attn.o_proj.register_forward_pre_hook(make_hook(L))
        for L in range(nL)
    ]
    model(**inputs, use_cache=False)
    for h in handles:
        h.remove()
    return out


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = (a * b).sum(-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return dot / np.clip(na * nb, 1e-8, None)


def pattern_scores(sim: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return [L,H] score maps for the three families."""
    cs_cf = sim["cs_cf"]
    cs_g = sim["cs_g"]
    cf_g = sim["cf_g"]
    cs_n = sim["cs_n"]
    cf_n = sim["cf_n"]
    g_n = sim["g_n"]

    # blind prior: noise/text stream shared, real images differ
    blind = g_n - 0.5 * (cs_g + cf_g)

    # visual+noise: CS/CF/Gauss agree, no_img differs
    visual_noise = (cs_cf + cs_g + cf_g) / 3.0 - cs_n

    # real vision: CS/CF agree, blind conditions differ
    vision_real = cs_cf - 0.5 * (cs_g + cs_n)

    return {
        "blind_prior": blind,
        "visual_noise": visual_noise,
        "vision_real": vision_real,
    }


def top_heads_from_matrix(mat: np.ndarray, n: int, min_layer: int = 0) -> list[dict]:
    nH = mat.shape[1]
    flat = mat.reshape(-1)
    idx = np.argsort(flat)[::-1]
    out = []
    for fi in idx:
        L, h = divmod(int(fi), nH)
        if L < min_layer:
            continue
        out.append({"layer": L, "head": h, "score": float(flat[fi])})
        if len(out) >= n:
            break
    return out


def summarize_patterns(
    records: list[dict], nL: int, nH: int, top_k: int = 20
) -> dict:
    """Aggregate per-pair top-K hits into frequency tables, split by task."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)

    out = {}
    for task, rows in by_task.items():
        freq = {
            pat: Counter() for pat in ("blind_prior", "visual_noise", "vision_real")
        }
        for r in rows:
            for pat in freq:
                for h in r["top"][pat][:top_k]:
                    key = f"L{h['layer']}H{h['head']}"
                    freq[pat][key] += 1

        n_pairs = len(rows)
        task_sum = {"n_pairs": n_pairs, "top_k": top_k, "patterns": {}}
        for pat, ctr in freq.items():
            ranked = [
                {
                    "head": k,
                    "hit_count": c,
                    "hit_frac": round(c / n_pairs, 4),
                }
                for k, c in ctr.most_common(30)
            ]
            task_sum["patterns"][pat] = ranked
        out[task] = task_sum
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--analyze_only", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_head_sims_4cond.jsonl"
    summary_path = args.out_dir / "pattern_summary.json"

    if args.analyze_only:
        records = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
        nL = records[0]["n_layers"]
        nH = records[0]["n_heads"]
        summary = summarize_patterns(records, nL, nH, args.top_k)
        summary_path.write_text(json.dumps(summary, indent=2))
        _print_summary(summary)
        return

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    items = items[: args.limit]

    print(
        f"Head sim 4cond per-pair n={len(items)} tasks={args.tasks}",
        flush=True,
    )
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

    records = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for i, item in enumerate(items):
            for task in args.tasks:
                prompt = build_prompt(item, task)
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
                        stable_seed(args.seed, "head_sim4", item["pair_id"], task),
                    ),
                }
                h = {
                    "commonsense": extract_head_outputs_last(
                        model, processor, imgs["commonsense"], prompt
                    ),
                    "counterfactual": extract_head_outputs_last(
                        model, processor, imgs["counterfactual"], prompt
                    ),
                    "gauss480": extract_head_outputs_last(
                        model, processor, imgs["gauss480"], prompt
                    ),
                    "no_img": extract_head_outputs_last(model, processor, None, prompt),
                }
                sim_mats = {
                    "cs_cf": cosine_rows(h["commonsense"], h["counterfactual"]),
                    "cs_g": cosine_rows(h["commonsense"], h["gauss480"]),
                    "cf_g": cosine_rows(h["counterfactual"], h["gauss480"]),
                    "cs_n": cosine_rows(h["commonsense"], h["no_img"]),
                    "cf_n": cosine_rows(h["counterfactual"], h["no_img"]),
                    "g_n": cosine_rows(h["gauss480"], h["no_img"]),
                }
                scores = pattern_scores(sim_mats)
                tops = {
                    pat: top_heads_from_matrix(scores[pat], args.top_k)
                    for pat in scores
                }

                rec = {
                    "pair_id": item["pair_id"],
                    "category": item["category"],
                    "task": task,
                    "n_layers": nL,
                    "n_heads": nH,
                    # full matrices as nested lists [L][H]
                    "sim": {k: v.tolist() for k, v in sim_mats.items()},
                    "pattern_scores": {k: v.tolist() for k, v in scores.items()},
                    "top": tops,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                records.append(rec)
                torch.cuda.empty_cache()

            if (i + 1) % 10 == 0:
                print(
                    f"  pair {i+1}/{len(items)} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    summary = summarize_patterns(records, nL, nH, args.top_k)
    summary["protocol"] = (
        "Per (pair, task): last-token head outputs pre-o_proj; cosine sim "
        "CS/CF/Gauss480/no_img. Pattern scores computed per pair (not meaned). "
        "Summary = how often each head appears in top-K per pattern, by task."
    )
    summary["n_pairs"] = len(items)
    summary["tasks"] = args.tasks
    summary_path.write_text(json.dumps(summary, indent=2))
    _print_summary(summary)
    print("DONE", args.out_dir, flush=True)


def _print_summary(summary: dict):
    for task in sorted(k for k in summary if k in ("qa", "mc")):
        print(f"\n=== TASK {task} (top-{summary[task]['top_k']} hit frequency / {summary[task]['n_pairs']} pairs) ===", flush=True)
        for pat, label in [
            ("blind_prior", "no_img↔Gauss high, CS/CF low"),
            ("visual_noise", "CS/CF/Gauss high, no_img low"),
            ("vision_real", "CS↔CF high, Gauss/no_img low"),
        ]:
            print(f"\n  [{pat}] {label}", flush=True)
            for h in summary[task]["patterns"][pat][:12]:
                print(
                    f"    {h['head']}  hits={h['hit_count']}/{summary[task]['n_pairs']} ({h['hit_frac']:.0%})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
