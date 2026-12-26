#!/usr/bin/env python3
"""Desc-conditioned steer: v = h(corrupt) − h(pureGauss), with both predictions shown.

Pipeline (same spirit as qwen25_mmbench_desc_steer_n50_noise):
  1) Caption corrupted image → description
  2) VQA prompt = description + question/options
  3) Prefill that prompt on corrupted and on pure Gauss σ
  4) v = h_last(corrupt) − h_last(pureσ)
  5) Free-decode:
       - baseline:      corrupt image, Q only
       - desc_corrupt:  corrupt image, desc+Q
       - pure_gauss:    pure Gauss image, desc+Q   ← show this answer
       - desc_steer*:   corrupt image, desc+Q + MeanAdd(v,γ)

Also writes pred_compare.jsonl with corrupt vs pure_gauss preds side-by-side.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)
from run_vlm_robustbench_desc_steer_n10_noise import (  # noqa: E402
    DESC_PROMPT,
    NOISE_AUGS,
    build_vqa_prompt_with_desc,
    dump,
    free_decode,
    generate_text,
    prefill_hs,
    pure_gauss_image,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

PREV_SAMPLE_IDS = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_desc_steer_n50_noise/sample_ids.json")
OUT_DEFAULT = (HERE.parent / "outputs" / "vlm_robustbench" / "qwen25_mmbench_desc_steer_n50_noise_gauss_pred")

DEFAULT_STEERS = [
    {"name": "desc_steer|L27|g1|σ480", "layer": 27, "gamma": 1.0},
    {"name": "desc_steer|L27|g1.5|σ480", "layer": 27, "gamma": 1.5},
    {"name": "desc_steer|L26|g1|σ480", "layer": 26, "gamma": 1.0},
]


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["aug"], int(r["index"]), r["config"]))
    return done


def summarize(jsonl: Path, config_names, augs) -> dict:
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((r["aug"], r["config"]), []).append(r)
    out = {"overall": {}, "by_aug": {a: {} for a in augs}, "delta_vs_baseline": {}}
    for name in config_names:
        all_rs = []
        for a in augs:
            rs = by.get((a, name), [])
            all_rs.extend(rs)
            if rs:
                acc = float(np.mean([r["correct"] for r in rs]))
                out["by_aug"][a][name] = {
                    "n": len(rs),
                    "acc": round(acc, 4),
                    "correct": int(sum(r["correct"] for r in rs)),
                }
        if all_rs:
            acc = float(np.mean([r["correct"] for r in all_rs]))
            out["overall"][name] = {
                "n": len(all_rs),
                "acc": round(acc, 4),
                "correct": int(sum(r["correct"] for r in all_rs)),
            }
    base = out["overall"].get("baseline", {}).get("acc")
    if base is not None:
        for name in config_names:
            if name == "baseline" or name not in out["overall"]:
                continue
            row = out["overall"][name]
            out["delta_vs_baseline"][name] = {
                "delta_acc": round(row["acc"] - base, 4),
                "baseline_acc": base,
                "steered_acc": row["acc"],
                "correct_delta": row["correct"] - out["overall"]["baseline"]["correct"],
            }
    return out


def compare_corrupt_vs_gauss(jsonl: Path) -> dict:
    """Pair desc_corrupt vs pure_gauss preds."""
    by = {}
    with jsonl.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["config"] not in ("desc_corrupt", "pure_gauss", "baseline"):
                continue
            key = (int(r["index"]), r["aug"])
            by.setdefault(key, {})[r["config"]] = r

    rows = []
    for (idx, aug), d in sorted(by.items()):
        if "desc_corrupt" not in d or "pure_gauss" not in d:
            continue
        c, g = d["desc_corrupt"], d["pure_gauss"]
        rows.append(
            {
                "index": idx,
                "aug": aug,
                "answer": c["answer"],
                "category": c.get("category"),
                "l2": c.get("l2"),
                "description": c.get("description"),
                "pred_corrupt": c["pred"],
                "pred_pure_gauss": g["pred"],
                "resp_corrupt": c.get("response"),
                "resp_pure_gauss": g.get("response"),
                "correct_corrupt": c["correct"],
                "correct_pure_gauss": g["correct"],
                "same_pred": c["pred"] == g["pred"],
                "baseline_pred": d.get("baseline", {}).get("pred"),
                "baseline_correct": d.get("baseline", {}).get("correct"),
            }
        )

    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "corrupt_acc": float(np.mean([r["correct_corrupt"] for r in rows])),
        "pure_gauss_acc": float(np.mean([r["correct_pure_gauss"] for r in rows])),
        "agreement_rate": float(np.mean([r["same_pred"] for r in rows])),
        "both_correct": int(sum(r["correct_corrupt"] and r["correct_pure_gauss"] for r in rows)),
        "corrupt_ok_gauss_fail": int(
            sum(r["correct_corrupt"] and not r["correct_pure_gauss"] for r in rows)
        ),
        "corrupt_fail_gauss_ok": int(
            sum((not r["correct_corrupt"]) and r["correct_pure_gauss"] for r in rows)
        ),
        "both_fail": int(
            sum((not r["correct_corrupt"]) and not r["correct_pure_gauss"] for r in rows)
        ),
        "by_aug": {
            a: {
                "n": int(sum(1 for r in rows if r["aug"] == a)),
                "corrupt_acc": float(
                    np.mean([r["correct_corrupt"] for r in rows if r["aug"] == a])
                ),
                "pure_gauss_acc": float(
                    np.mean([r["correct_pure_gauss"] for r in rows if r["aug"] == a])
                ),
                "agreement": float(
                    np.mean([r["same_pred"] for r in rows if r["aug"] == a])
                ),
            }
            for a in sorted({r["aug"] for r in rows})
        },
        "examples_disagree": [
            {
                "index": r["index"],
                "aug": r["aug"],
                "answer": r["answer"],
                "pred_corrupt": r["pred_corrupt"],
                "pred_pure_gauss": r["pred_pure_gauss"],
                "correct_corrupt": r["correct_corrupt"],
                "correct_pure_gauss": r["correct_pure_gauss"],
            }
            for r in rows
            if not r["same_pred"]
        ][:30],
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--sample_ids", type=Path, default=PREV_SAMPLE_IDS)
    p.add_argument("--n", type=int, default=50, help="if no sample_ids, sample n")
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--sigma", type=float, default=480.0)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=11)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--desc_tokens", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    steers = DEFAULT_STEERS
    layers = sorted({s["layer"] for s in steers})
    configs = [
        {"name": "baseline", "layer": None, "gamma": 0.0, "image": "corrupt", "prompt": "q"},
        {
            "name": "desc_corrupt",
            "layer": None,
            "gamma": 0.0,
            "image": "corrupt",
            "prompt": "desc",
        },
        {
            "name": "pure_gauss",
            "layer": None,
            "gamma": 0.0,
            "image": "pure",
            "prompt": "desc",
        },
    ] + [
        {**s, "image": "corrupt", "prompt": "desc"} for s in steers
    ]
    config_names = [c["name"] for c in configs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    desc_jsonl = args.out_dir / "descriptions.jsonl"
    compare_jsonl = args.out_dir / "pred_compare.jsonl"

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": [
                "1. Generate detailed description from corrupted image",
                "2. Build VQA prompt = description + question/options",
                "3. Prefill prompt on corrupted and on pure Gauss sigma",
                "4. v = h(corrupted) - h(pure_sigma)",
                "5. Free-decode on corrupt (baseline/desc/steer) AND on pure_gauss (desc+Q)",
            ],
            "desc_prompt": DESC_PROMPT,
            "sigma_pure": args.sigma,
            "severity": args.severity,
            "augs": args.augs,
            "sample_ids": str(args.sample_ids),
            "configs": config_names,
            "steers": steers,
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    if args.sample_ids.exists():
        samples = json.loads(args.sample_ids.read_text())
        idxs = [int(s["ds_i"]) for s in samples]
        dump(args.out_dir / "sample_ids.json", samples)
        print(f"reusing {len(idxs)} sample ids from {args.sample_ids}", flush=True)
    else:
        rng = np.random.default_rng(args.sample_seed)
        idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
        dump(
            args.out_dir / "sample_ids.json",
            [
                {
                    "ds_i": i,
                    "index": int(dataset[i]["index"]),
                    "category": dataset[i]["category"],
                    "l2": dataset[i]["L2-category"],
                }
                for i in idxs
            ],
        )

    print(
        f"n={len(idxs)} sigma={args.sigma} augs={args.augs} configs={config_names}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout, desc_jsonl.open("a") as dout, compare_jsonl.open(
        "a"
    ) as cout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            need_any = any(
                (aug, mm_idx, cfg["name"]) not in done
                for aug in args.augs
                for cfg in configs
            )
            if not need_any:
                continue

            base_prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)
            answer = str(data["answer"]).strip().upper()

            for aug_name in args.augs:
                need = [c for c in configs if (aug_name, mm_idx, c["name"]) not in done]
                if not need:
                    continue

                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                corrupted = augmenter([clean], j)[0]

                description = generate_text(
                    model, processor, corrupted, DESC_PROMPT, args.desc_tokens
                )
                dout.write(
                    json.dumps(
                        {
                            "index": mm_idx,
                            "aug": aug_name,
                            "severity": args.severity,
                            "description": description,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                dout.flush()

                prompt_desc = build_vqa_prompt_with_desc(base_prompt, description)
                pure = pure_gauss_image(
                    corrupted.size,
                    args.sigma,
                    stable_seed(args.seed, "pureσ", mm_idx, aug_name, args.severity),
                )

                # HS for steering (always on desc+Q)
                hs_c = prefill_hs(model, processor, corrupted, prompt_desc, layers)
                hs_p = prefill_hs(model, processor, pure, prompt_desc, layers)
                vecs = {L: (hs_c[L] - hs_p[L]).contiguous() for L in layers}

                preds_this = {}
                for cfg in need:
                    img = pure if cfg.get("image") == "pure" else corrupted
                    prompt = base_prompt if cfg.get("prompt") == "q" else prompt_desc

                    if cfg["layer"] is None:
                        text = free_decode(
                            model, processor, img, prompt, args.max_new_tokens
                        )
                    else:
                        hooks = []
                        try:
                            hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(hk)
                            text = free_decode(
                                model, processor, img, prompt, args.max_new_tokens
                            )
                        finally:
                            for h in hooks:
                                h.detach()

                    pred = extract_answer_letter(text)
                    rec = {
                        "sample_i": j,
                        "index": mm_idx,
                        "aug": aug_name,
                        "severity": args.severity,
                        "sigma_pure": args.sigma,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "image_used": cfg.get("image"),
                        "category": data.get("category"),
                        "l2": data.get("L2-category"),
                        "description": description,
                        "answer": answer,
                        "pred": pred,
                        "correct": bool(pred) and pred == answer,
                        "response": text,
                        "vnorm": {str(L): float(vecs[L].norm()) for L in layers},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add((aug_name, mm_idx, cfg["name"]))
                    n_run += 1
                    preds_this[cfg["name"]] = rec

                # side-by-side compare row when both exist (this run or prior)
                # reload from preds_this + done file is heavy; write if both in this batch
                if "desc_corrupt" in preds_this and "pure_gauss" in preds_this:
                    c = preds_this["desc_corrupt"]
                    g = preds_this["pure_gauss"]
                    cout.write(
                        json.dumps(
                            {
                                "index": mm_idx,
                                "aug": aug_name,
                                "answer": answer,
                                "category": data.get("category"),
                                "l2": data.get("L2-category"),
                                "description": description,
                                "pred_corrupt": c["pred"],
                                "pred_pure_gauss": g["pred"],
                                "resp_corrupt": c["response"],
                                "resp_pure_gauss": g["response"],
                                "correct_corrupt": c["correct"],
                                "correct_pure_gauss": g["correct"],
                                "same_pred": c["pred"] == g["pred"],
                                "baseline_pred": preds_this.get("baseline", {}).get(
                                    "pred"
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    cout.flush()
                    print(
                        f"  [{mm_idx}/{aug_name}] ans={answer}  "
                        f"corrupt={c['pred']}({'✓' if c['correct'] else '✗'})  "
                        f"pureGauss={g['pred']}({'✓' if g['correct'] else '✗'})  "
                        f"same={c['pred']==g['pred']}",
                        flush=True,
                    )

                del hs_c, hs_p, vecs
                torch.cuda.empty_cache()

            dt = time.time() - t0
            print(
                f"sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f}/s",
                flush=True,
            )
            dump(
                args.out_dir / "summary.json",
                summarize(jsonl, config_names, args.augs),
            )

    summary = summarize(jsonl, config_names, args.augs)
    cmp = compare_corrupt_vs_gauss(jsonl)
    dump(args.out_dir / "summary.json", summary)
    dump(args.out_dir / "corrupt_vs_gauss_summary.json", cmp)
    print("\n=== OVERALL ===", flush=True)
    print(json.dumps(summary.get("overall", {}), indent=2), flush=True)
    print("\n=== CORRUPT vs PURE_GAUSS ===", flush=True)
    print(
        json.dumps({k: v for k, v in cmp.items() if k != "examples_disagree"}, indent=2),
        flush=True,
    )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
