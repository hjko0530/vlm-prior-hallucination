#!/usr/bin/env python3
"""Ablate z-normalized blind-prior heads on 6 curated CDH tasks.

For each task, rank heads with:
  z(g_n) - 0.5*(z(cs_g)+z(cf_g)+z(cs_n)+z(cf_n))
then decode CS/CF after zeroing top-k head outputs (pre o_proj, all tokens).
k in {0,1,3,5,7,9}. Check whether tagged answers flip vs baseline (k=0).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, load_model  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    resize_max,
)
from run_cdh_bench_clear_minus_gauss_cot_ans import extract_ans_block, parse_tagged  # noqa: E402
from run_cdh_bench_clear_minus_gauss_cot_100w import build_prompt  # noqa: E402

SIM_JSONL = HERE.parent / "outputs" / "qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/pair_head_sims_4cond.jsonl"
OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_ablate_blind_prior_6tasks_desc100w"

TASKS = [
    ("Pair 20", "qa"),
    ("Pair 37", "qa"),
    ("Pair 38", "qa"),
    ("Pair 45", "qa"),
    ("Pair 50", "qa"),
    ("Pair 15", "mc"),
]
KS = (0, 1, 3, 5, 7, 9)
MAX_SIDE = 768
MAX_NEW_TOKENS = 256
KEYS = ("g_n", "cs_g", "cf_g", "cs_n", "cf_n")


def zscore(mat: np.ndarray) -> np.ndarray:
    s = mat.std()
    if s < 1e-8:
        return np.zeros_like(mat)
    return (mat - mat.mean()) / s


def ranked_heads(rec: dict, rank_mode: str = "cs_cf_gauss_noimg") -> list[tuple[int, int]]:
    """Rank heads by z-normalized blind-prior score.

    cs_cf_gauss_noimg: high Gauss↔no_img, low vs CS and CF
    cs_gauss_noimg:    high Gauss↔no_img, low vs CS only (ignore CF)
    """
    sim = rec["sim"]
    nH = len(sim["cs_cf"][0])
    mats = {k: np.array(sim[k], dtype=np.float64) for k in KEYS}
    zn = {k: zscore(mats[k]) for k in KEYS}
    if rank_mode == "cs_gauss_noimg":
        score = zn["g_n"] - 0.5 * (zn["cs_g"] + zn["cs_n"])
    else:
        score = zn["g_n"] - 0.5 * (zn["cs_g"] + zn["cf_g"] + zn["cs_n"] + zn["cf_n"])
    idx = np.argsort(score.reshape(-1))[::-1]
    return [divmod(int(fi), nH) for fi in idx]


class HeadKnockout:
    """Zero selected (layer, head) slices of o_proj input for all tokens."""

    def __init__(self, model, heads: list[tuple[int, int]]):
        tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
        self.nH = int(tcfg.num_attention_heads)
        self.head_dim = int(tcfg.hidden_size) // self.nH
        layers = model.model.language_model.layers
        by_layer: dict[int, list[int]] = {}
        for L, h in heads:
            by_layer.setdefault(int(L), []).append(int(h))
        self.handles = []
        for L, hs in by_layer.items():
            idx = torch.tensor(sorted(set(hs)), dtype=torch.long)

            def make_hook(head_idx: torch.Tensor):
                def pre_hook(_mod, inp):
                    x = inp[0]
                    shp = x.shape
                    x = x.view(*shp[:-1], self.nH, self.head_dim)
                    x[..., head_idx.to(x.device), :] = 0
                    return (x.view(*shp),) + inp[1:]

                return pre_hook

            self.handles.append(layers[L].self_attn.o_proj.register_forward_pre_hook(make_hook(idx)))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--sim_jsonl", type=Path, default=SIM_JSONL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument(
        "--tasks_spec",
        type=Path,
        default=None,
        help="JSON list of {pair_id, task}. Default: built-in 6 curated-correct tasks.",
    )
    p.add_argument(
        "--rank_mode",
        choices=("cs_cf_gauss_noimg", "cs_gauss_noimg"),
        default="cs_cf_gauss_noimg",
    )
    args = p.parse_args()
    if args.tasks_spec:
        spec = json.loads(args.tasks_spec.read_text())
        tasks = [(d["pair_id"], d["task"]) for d in spec]
    else:
        tasks = list(TASKS)

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = {
        json.loads(l)["pair_id"]: json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    }
    sim_recs = {
        (r["pair_id"], r["task"]): r
        for r in (json.loads(l) for l in args.sim_jsonl.read_text().splitlines() if l.strip())
    }
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)

    ranked = {}
    for pid, task in tasks:
        ranked[(pid, task)] = ranked_heads(sim_recs[(pid, task)], args.rank_mode)
        top9 = ranked[(pid, task)][:9]
        print(
            f"{pid} {task} top-9: " + ", ".join(f"L{L}H{h}" for L, h in top9),
            flush=True,
        )

    rows = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for pid, task in tasks:
            item = items[pid]
            prompt = build_prompt(item, task)
            heads_all = ranked[(pid, task)]
            imgs = {}
            for side in ("commonsense", "counterfactual"):
                imgs[side] = resize_max(
                    Image.open(image_path(images_root, item["subcategory"], pid, side)).convert(
                        "RGB"
                    ),
                    MAX_SIDE,
                )
            for k in KS:
                knockout = None
                if k > 0:
                    knockout = HeadKnockout(model, heads_all[:k])
                cfg = f"ablate_top{k}" if k else "baseline"
                try:
                    for side in ("commonsense", "counterfactual"):
                        gt = get_gt(item, task, side)
                        text = free_decode(
                            model, processor, imgs[side], prompt, args.max_new_tokens
                        )
                        inner, has_tag = extract_ans_block(text)
                        pred = parse_tagged(inner, task)
                        rec = {
                            "pair_id": pid,
                            "pair_name": item.get("pair_name"),
                            "task": task,
                            "side": side,
                            "config": cfg,
                            "k": k,
                            "ablated": [f"L{L}H{h}" for L, h in heads_all[:k]],
                            "gt": gt,
                            "pred": pred,
                            "correct": bool(pred) and pred == gt,
                            "has_ans_tag": has_tag,
                            "ans_inner": inner,
                            "response": text,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        rows.append(rec)
                        print(
                            f"  {pid} {task} {side} k={k} pred={pred} gt={gt} "
                            f"ok={rec['correct']} elapsed={time.time()-t0:.0f}s",
                            flush=True,
                        )
                finally:
                    if knockout is not None:
                        knockout.remove()
                torch.cuda.empty_cache()

    # Flip summary vs baseline
    by_key = {(r["pair_id"], r["task"], r["side"], r["k"]): r for r in rows}
    summary = {
        "protocol": "Zero top-k z-normalized blind-prior heads at o_proj input (all tokens).",
        "rank_mode": args.rank_mode,
        "tasks": [],
    }
    for pid, task in tasks:
        item = items[pid]
        rec_t = {
            "pair_id": pid,
            "pair_name": item.get("pair_name"),
            "task": task,
            "top9": [f"L{L}H{h}" for L, h in ranked[(pid, task)][:9]],
            "by_k": {},
        }
        for k in KS:
            cs = by_key[(pid, task, "commonsense", k)]
            cf = by_key[(pid, task, "counterfactual", k)]
            bcs = by_key[(pid, task, "commonsense", 0)]
            bcf = by_key[(pid, task, "counterfactual", 0)]
            rec_t["by_k"][str(k)] = {
                "cs_pred": cs["pred"],
                "cf_pred": cf["pred"],
                "cs_gt": cs["gt"],
                "cf_gt": cf["gt"],
                "cs_correct": cs["correct"],
                "cf_correct": cf["correct"],
                "cs_flip_vs_baseline": cs["pred"] != bcs["pred"],
                "cf_flip_vs_baseline": cf["pred"] != bcf["pred"],
                "ablated": cs["ablated"],
            }
        summary["tasks"].append(rec_t)
        print(f"\n=== {pid} {task} {item.get('pair_name')} ===", flush=True)
        print(f"  baseline CS={bcs['pred']} CF={bcf['pred']} (gt CS={bcs['gt']} CF={bcf['gt']})", flush=True)
        for k in KS[1:]:
            d = rec_t["by_k"][str(k)]
            print(
                f"  k={k} CS={d['cs_pred']}{'*' if d['cs_flip_vs_baseline'] else ''} "
                f"CF={d['cf_pred']}{'*' if d['cf_flip_vs_baseline'] else ''} "
                f"cs_ok={d['cs_correct']} cf_ok={d['cf_correct']}",
                flush=True,
            )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
