#!/usr/bin/env python3
"""Task-specific CF image-info head ablation (VC-style).

Protocol
--------
1. Load per-task head ranking from cf_img_info (info = A_img * ||aV_img|| on CF).
2. Baseline free-decode on CF image → identify visual-faithful tasks
   (answer_mode == counterfactual).
3. For every task: force-score P(cs_gt) and P(cf_gt) under baseline + ablations.
4. For visual-faithful tasks: cumulative top-k ablation (high→low info), free-decode
   until answer flips away from CF (or max_k).
5. Causal hit if:
   - free-decode flips CF→non-CF (visual-faithful tasks), OR
   - ΔP(cf) = P_ablate(cf) - P_base(cf)  ≤ −0.10   (CF prob drops by ≥10pp
     on softmax{cs,cf}) — heads whose image write was supporting the CF answer.

Ablation: zero selected heads at o_proj input (all tokens), same as prior knockouts.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_ablate_blind_prior_heads import HeadKnockout  # noqa: E402
from run_cdh_bench_clear_minus_gauss_cot_ans import extract_ans_block, parse_tagged  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    resize_max,
)
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt, classify_pred  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    load_model,
)

INFO_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_cf_img_info_vc_style_n50"
OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_ablate_cf_img_info_vc_style_n50"
MAX_SIDE = 768
MAX_NEW_TOKENS = 32
CUM_KS = (1, 2, 3, 5, 8, 12, 20, 30)
SINGLE_TOP = 15
DELTA_P_THRESH = 0.10


def answer_variants(tokenizer, ans: str, task: str) -> list[list[int]]:
    """Token-id variants for first-token / short continuation scoring."""
    ans = ans.strip()
    forms: list[str] = []
    if task == "qa":
        a = ans.lower()
        forms = [a, a.capitalize(), f"<ans>{a}</ans>", f"<ans>{a.capitalize()}</ans>"]
    else:
        a = ans.upper()
        forms = [a, f"{a}.", f"<ans>{a}</ans>", f" {a}"]
    out = []
    seen = set()
    for f in forms:
        ids = tokenizer.encode(f, add_special_tokens=False)
        if not ids:
            continue
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        out.append(ids)
    return out


@torch.no_grad()
def force_score_pair(
    model, processor, image, prompt: str, cs_gt: str, cf_gt: str, task: str
) -> dict:
    """Score cs/cf answers; report first-token best-variant probs + 2-way softmax."""
    tokenizer = processor.tokenizer
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    del out

    def best_first(ans: str) -> dict:
        best = None
        for ids in answer_variants(tokenizer, ans, task):
            tid = ids[0]
            logp = float(lp[tid].item())
            entry = {
                "form_ids": ids,
                "first_token": tid,
                "logprob": logp,
                "prob": math.exp(logp),
                "token_str": tokenizer.decode([tid]),
            }
            if best is None or entry["logprob"] > best["logprob"]:
                best = entry
        return best

    cs = best_first(cs_gt)
    cf = best_first(cf_gt)
    # 2-way softmax over the two best first-token logprobs
    m = max(cs["logprob"], cf["logprob"])
    e_cs = math.exp(cs["logprob"] - m)
    e_cf = math.exp(cf["logprob"] - m)
    z = e_cs + e_cf
    p2_cs = e_cs / z
    p2_cf = e_cf / z
    return {
        "cs": cs,
        "cf": cf,
        "p2_cs": p2_cs,
        "p2_cf": p2_cf,
        "margin_cf_minus_cs": cf["logprob"] - cs["logprob"],
    }


def load_rankings(info_dir: Path) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Map (pair_id, task) → heads ranked by info score high→low."""
    npz = np.load(info_dir / "cf_img_info_heads.npz", allow_pickle=True)
    meta = json.loads(str(npz["meta"]))
    info = npz["info"]  # [N, L, H]
    out = {}
    for i, m in enumerate(meta):
        mat = np.asarray(info[i], dtype=np.float64)
        nH = mat.shape[1]
        order = np.argsort(mat.reshape(-1))[::-1]
        heads = [divmod(int(fi), nH) for fi in order]
        out[(m["pair_id"], m["task"])] = heads
    return out


def parse_pred(resp: str, task: str) -> str | None:
    inner, has_tag = extract_ans_block(resp)
    return parse_tagged(inner if has_tag else resp, task)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--info_dir", type=Path, default=INFO_DEFAULT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--tasks", nargs="+", default=["qa"])
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--delta_p", type=float, default=DELTA_P_THRESH)
    p.add_argument(
        "--free_decode_all",
        action="store_true",
        help="Also free-decode ablations on sticky tasks (default: free-decode only visual-faithful).",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    rankings = load_rankings(args.info_dir)
    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ][: args.limit]
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "ablate_results.jsonl"

    print(
        f"CF img-info ablation n={len(items)} tasks={args.tasks} "
        f"cum_ks={CUM_KS} single_top={SINGLE_TOP} ΔP(cf)≤−{args.delta_p}",
        flush=True,
    )
    model, processor = load_model(args.model_path)

    rows = []
    faithful: list[tuple[str, str]] = []
    t0 = time.time()

    with jsonl.open("w") as fout:
        for item in items:
            pid = item["pair_id"]
            cf_img = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], pid, "counterfactual")
                ).convert("RGB"),
                MAX_SIDE,
            )
            for task in args.tasks:
                key = (pid, task)
                if key not in rankings:
                    print(f"  SKIP {pid} {task}: no ranking", flush=True)
                    continue
                heads_ranked = rankings[key]
                prompt = build_prompt(item, task)
                cs_gt = get_gt(item, task, "commonsense")
                cf_gt = get_gt(item, task, "counterfactual")

                # ---- baseline ----
                resp0 = free_decode(
                    model, processor, cf_img, prompt, max_new_tokens=args.max_new_tokens
                )
                pred0 = parse_pred(resp0, task)
                mode0 = classify_pred(pred0, cs_gt, cf_gt)
                force0 = force_score_pair(
                    model, processor, cf_img, prompt, cs_gt, cf_gt, task
                )
                is_faithful = mode0 == "counterfactual"
                if is_faithful:
                    faithful.append(key)

                base_rec = {
                    "pair_id": pid,
                    "task": task,
                    "cfg": "baseline",
                    "heads": [],
                    "pred": pred0,
                    "answer_mode": mode0,
                    "correct_cf": pred0 == cf_gt,
                    "response": resp0,
                    "force": force0,
                    "visual_faithful": is_faithful,
                }
                fout.write(json.dumps(base_rec) + "\n")
                fout.flush()
                rows.append(base_rec)
                print(
                    f"  {pid} {task} BASE pred={pred0} mode={mode0} "
                    f"p2_cf={force0['p2_cf']:.3f} faithful={is_faithful} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

                # Free-decode knockout only on visual-faithful (step 2);
                # force-score every task (step 2 alt / all-tasks).
                do_free_ablate = is_faithful or args.free_decode_all

                # ---- cumulative top-k ----
                flipped_at = None
                for k in CUM_KS:
                    heads = heads_ranked[:k]
                    ko = HeadKnockout(model, heads)
                    try:
                        force = force_score_pair(
                            model, processor, cf_img, prompt, cs_gt, cf_gt, task
                        )
                        pred = None
                        mode = None
                        resp = None
                        if do_free_ablate:
                            resp = free_decode(
                                model,
                                processor,
                                cf_img,
                                prompt,
                                max_new_tokens=args.max_new_tokens,
                            )
                            pred = parse_pred(resp, task)
                            mode = classify_pred(pred, cs_gt, cf_gt)
                    finally:
                        ko.remove()

                    d_p2 = force["p2_cf"] - force0["p2_cf"]
                    flip = (
                        is_faithful
                        and pred is not None
                        and mode != "counterfactual"
                        and mode0 == "counterfactual"
                    )
                    if flip and flipped_at is None:
                        flipped_at = k
                    rec = {
                        "pair_id": pid,
                        "task": task,
                        "cfg": f"cum_top{k}",
                        "heads": [f"L{L}H{h}" for L, h in heads],
                        "pred": pred,
                        "answer_mode": mode,
                        "correct_cf": (pred == cf_gt) if pred is not None else None,
                        "response": resp,
                        "force": force,
                        "delta_p2_cf": d_p2,
                        "causal_flip": bool(flip),
                        "causal_dP": bool(d_p2 <= -args.delta_p),
                        "visual_faithful": is_faithful,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)
                    mark = []
                    if flip:
                        mark.append("FLIP")
                    if d_p2 <= -args.delta_p:
                        mark.append(f"dP_drop={d_p2:+.2f}")
                    print(
                        f"    cum{k:02d} pred={pred} mode={mode} "
                        f"p2_cf={force['p2_cf']:.3f} dP={d_p2:+.3f} "
                        f"{' '.join(mark)}",
                        flush=True,
                    )

                # ---- single-head top-N (force always; free-decode if faithful) ----
                for rank, (L, h) in enumerate(heads_ranked[:SINGLE_TOP], start=1):
                    ko = HeadKnockout(model, [(L, h)])
                    try:
                        force = force_score_pair(
                            model, processor, cf_img, prompt, cs_gt, cf_gt, task
                        )
                        pred = mode = resp = None
                        if is_faithful:
                            resp = free_decode(
                                model,
                                processor,
                                cf_img,
                                prompt,
                                max_new_tokens=args.max_new_tokens,
                            )
                            pred = parse_pred(resp, task)
                            mode = classify_pred(pred, cs_gt, cf_gt)
                    finally:
                        ko.remove()
                    d_p2 = force["p2_cf"] - force0["p2_cf"]
                    flip = (
                        is_faithful
                        and pred is not None
                        and mode != "counterfactual"
                        and mode0 == "counterfactual"
                    )
                    rec = {
                        "pair_id": pid,
                        "task": task,
                        "cfg": f"single_r{rank}",
                        "heads": [f"L{L}H{h}"],
                        "rank": rank,
                        "pred": pred,
                        "answer_mode": mode,
                        "response": resp,
                        "force": force,
                        "delta_p2_cf": d_p2,
                        "causal_flip": bool(flip),
                        "causal_dP": bool(d_p2 <= -args.delta_p),
                        "visual_faithful": is_faithful,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    rows.append(rec)
                    if flip or d_p2 <= -args.delta_p:
                        print(
                            f"    single L{L}H{h} (r{rank}) "
                            f"pred={pred} dP={d_p2:+.3f} "
                            f"{'FLIP' if flip else ''} "
                            f"{'dP_DROP' if d_p2 <= -args.delta_p else ''}",
                            flush=True,
                        )

    summarize(rows, faithful, args.out_dir, args.delta_p)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, faithful, out_dir: Path, delta_p: float) -> None:
    by_task = {}
    for r in rows:
        by_task.setdefault((r["pair_id"], r["task"]), []).append(r)

    summary = {
        "n_tasks": len(by_task),
        "n_visual_faithful": len(faithful),
        "visual_faithful": [{"pair_id": a, "task": b} for a, b in faithful],
        "delta_p_thresh": delta_p,
        "delta_p_rule": "causal_dP if delta_p2_cf <= -delta_p (CF prob drop)",
        "causal_hits": [],
        "faithful_flip_min_k": [],
    }
    for (pid, task), rs in by_task.items():
        base = next(x for x in rs if x["cfg"] == "baseline")
        hits = [
            x
            for x in rs
            if x.get("causal_flip")
            or (
                x.get("delta_p2_cf") is not None
                and float(x["delta_p2_cf"]) <= -delta_p
            )
        ]
        for h in hits:
            summary["causal_hits"].append(
                {
                    "pair_id": pid,
                    "task": task,
                    "cfg": h["cfg"],
                    "heads": h["heads"],
                    "causal_flip": h.get("causal_flip"),
                    "causal_dP": h.get("causal_dP"),
                    "delta_p2_cf": h.get("delta_p2_cf"),
                    "pred": h.get("pred"),
                    "answer_mode": h.get("answer_mode"),
                    "base_mode": base["answer_mode"],
                    "base_p2_cf": base["force"]["p2_cf"],
                    "ablate_p2_cf": h["force"]["p2_cf"],
                }
            )
        if base.get("visual_faithful"):
            flips = [
                x
                for x in rs
                if x["cfg"].startswith("cum_") and x.get("causal_flip")
            ]
            if flips:
                # smallest k
                def k_of(cfg: str) -> int:
                    return int(cfg.replace("cum_top", ""))

                best = min(flips, key=lambda x: k_of(x["cfg"]))
                summary["faithful_flip_min_k"].append(
                    {
                        "pair_id": pid,
                        "task": task,
                        "min_k": k_of(best["cfg"]),
                        "heads": best["heads"],
                        "new_mode": best["answer_mode"],
                    }
                )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(f"visual_faithful={len(faithful)} / {len(by_task)}", flush=True)
    print(f"causal_hit rows={len(summary['causal_hits'])}", flush=True)
    for x in summary["faithful_flip_min_k"]:
        print(
            f"  FLIP {x['pair_id']} {x['task']} at cum_top{x['min_k']} → {x['new_mode']}",
            flush=True,
        )
    # unique heads that appear in any dP or flip hit
    head_hits: dict[str, int] = {}
    for h in summary["causal_hits"]:
        if h["cfg"].startswith("single_"):
            for name in h["heads"]:
                head_hits[name] = head_hits.get(name, 0) + 1
    if head_hits:
        top = sorted(head_hits.items(), key=lambda kv: -kv[1])[:20]
        print("single-head causal frequency:", top, flush=True)


if __name__ == "__main__":
    main()
