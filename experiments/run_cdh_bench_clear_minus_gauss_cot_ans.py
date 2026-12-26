#!/usr/bin/env python3
"""CDH-Bench CoT: v = h(clear) − h(pureGauss), decode on clear.

Prompt asks for careful reasoning, then a final answer in <ans>...</ans>.
Score only the tagged answer. Also report <ans> format compliance to see
whether last-token steering (L27 γ=2) harms structured reasoning.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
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
    extract_letter,
    extract_yes_no,
    free_decode,
    get_gt,
    image_path,
    prefill_last_hs,
    pure_gauss_image,
    resize_max,
)

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_clear_minus_gauss_L27_g2_s480_cot_ans"

LAYER = 27
GAMMA = 2.0
SIGMA_PURE = 480.0
MAX_SIDE = 768
ANS_RE = re.compile(r"<ans>\s*(.*?)\s*</ans>", re.IGNORECASE | re.DOTALL)


def build_cot_prompt(item: dict, task: str) -> str:
    if task == "qa":
        q = item["direct_qa"]["question"]
        return (
            f"{q}\n"
            "Reason carefully step by step about what is actually visible in the image. "
            "Do not ignore visual details even if they conflict with common sense. "
            "After reasoning, put your final answer in an <ans></ans> block. "
            "The answer inside <ans> must be exactly yes or no.\n"
            "Format:\n<ans>yes</ans>\nor\n<ans>no</ans>"
        )
    opts = "\n".join(item["multiple_choice"]["options"])
    q = item["multiple_choice"]["question"]
    return (
        f"{q}\n{opts}\n"
        "Reason carefully step by step about what is actually visible in the image. "
        "Do not ignore visual details even if they conflict with common sense. "
        "After reasoning, put your final answer in an <ans></ans> block. "
        "The answer inside <ans> must be a single letter: A, B, C, or D.\n"
        "Format:\n<ans>A</ans>"
    )


def extract_ans_block(text: str) -> tuple[str | None, bool]:
    """Return (inner_text, has_tag). Last <ans> wins if multiple."""
    matches = list(ANS_RE.finditer(text or ""))
    if not matches:
        return None, False
    inner = matches[-1].group(1).strip()
    inner = re.sub(r"\s+", " ", inner)
    return inner, True


def parse_tagged(inner: str | None, task: str) -> str | None:
    if not inner:
        return None
    if task == "qa":
        return extract_yes_no(inner)
    return extract_letter(inner)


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


def metrics(subset: list[dict]) -> dict | None:
    if not subset:
        return None
    by_pair = {}
    for r in subset:
        by_pair.setdefault(r["pair_id"], {})[r["side"]] = r
    cs = [r for r in subset if r["side"] == "commonsense"]
    cf = [r for r in subset if r["side"] == "counterfactual"]

    def acc(xs):
        return float(np.mean([r["correct"] for r in xs])) if xs else float("nan")

    def tag_rate(xs):
        return float(np.mean([r["has_ans_tag"] for r in xs])) if xs else float("nan")

    def parse_ok_rate(xs):
        return float(np.mean([r["pred"] is not None for r in xs])) if xs else float("nan")

    both = 0
    n_pairs = 0
    for d in by_pair.values():
        if "commonsense" in d and "counterfactual" in d:
            n_pairs += 1
            if d["commonsense"]["correct"] and d["counterfactual"]["correct"]:
                both += 1
    cs_acc, cf_acc = acc(cs), acc(cf)
    return {
        "n": len(subset),
        "n_cs": len(cs),
        "n_cf": len(cf),
        "n_pairs": n_pairs,
        "cs_acc": round(cs_acc, 4),
        "cf_acc": round(cf_acc, 4),
        "gap_cs_minus_cf": round(cs_acc - cf_acc, 4),
        "ccr": round(both / n_pairs, 4) if n_pairs else None,
        "overall_acc": round(float(np.mean([r["correct"] for r in subset])), 4),
        "ans_tag_rate": round(tag_rate(subset), 4),
        "ans_tag_rate_cs": round(tag_rate(cs), 4),
        "ans_tag_rate_cf": round(tag_rate(cf), 4),
        "parsed_pred_rate": round(parse_ok_rate(subset), 4),
        "n_missing_ans_tag": int(sum(not r["has_ans_tag"] for r in subset)),
        "n_tag_but_unparsed": int(
            sum(r["has_ans_tag"] and r["pred"] is None for r in subset)
        ),
        "mean_response_chars": round(
            float(np.mean([len(r.get("response") or "") for r in subset])), 1
        ),
    }


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    out = {"by_config_task": {}, "by_config_task_category": {}}
    for cfg in sorted({r["config"] for r in rows}):
        for task in sorted({r["task"] for r in rows}):
            sub = [r for r in rows if r["config"] == cfg and r["task"] == task]
            out["by_config_task"][f"{cfg}|{task}"] = metrics(sub)
            for cat in sorted({r["category"] for r in sub}):
                out["by_config_task_category"][f"{cfg}|{task}|{cat}"] = metrics(
                    [r for r in sub if r["category"] == cat]
                )
    return out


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
    p.add_argument("--max_new_tokens", type=int, default=256)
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
                    "CoT prompt; final answer in <ans></ans>. "
                    "v = h(clear) − h(pureGauss); MeanAdd last-token at L; decode on clear. "
                    "Score only tagged <ans> (missing tag = incorrect)."
                ),
                "model": str(args.model_path),
                "layer": args.layer,
                "gamma": args.gamma,
                "sigma_pure": args.sigma_pure,
                "decode_image": "clear",
                "max_new_tokens": args.max_new_tokens,
                "tasks": args.tasks,
                "n_pairs": len(items),
                "configs": configs,
            },
            indent=2,
        )
    )

    print(
        f"CDH CoT clear−gauss n={len(items)} L={args.layer} g={args.gamma} "
        f"σ_pure={args.sigma_pure} tokens={args.max_new_tokens}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_cot_prompt(item, task)
                for side in ("commonsense", "counterfactual"):
                    gt = get_gt(item, task, side)
                    need = [
                        c for c in configs if (pair_id, side, task, c) not in done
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
                            args.seed, "cdh_cot", pair_id, side, task, "pure"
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

                        inner, has_tag = extract_ans_block(text)
                        pred = parse_tagged(inner, task)
                        ok = bool(pred) and pred == gt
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
                            "ans_inner": inner,
                            "has_ans_tag": has_tag,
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
                            f"CCR={m['ccr']:.3f} tag={m['ans_tag_rate']:.3f} "
                            f"miss_tag={m['n_missing_ans_tag']}",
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
                f"acc={m['overall_acc']:.3f} tag={m['ans_tag_rate']:.3f} "
                f"miss={m['n_missing_ans_tag']} n={m['n']}",
                flush=True,
            )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
