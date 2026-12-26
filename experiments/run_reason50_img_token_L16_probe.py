#!/usr/bin/env python3
"""Img-token steer (best L16|g2|σ160) on full MMBench reasoning50 — no curation.

Same 50 reasoning items as reason50_top3 (sample_seed=7).
Probe augs (sev 1/3/5 + binaries + none), not the curated clear_ok→corrupt_fail subset.

Configs:
  - baseline
  - last_token|L27|g2|σ160   (prior last-token recipe)
  - img_tokens|L16|g2|σ160   (best from curated search)

v = h(corrupt) − h(corrupt+σ) ; img_tokens applies at every image token.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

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
from run_vlm_robustbench_reason50_option_swap import build_work  # noqa: E402
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    dump,
    free_decode,
    prefill_hs,
    resize_max,
    select_reasoning_idxs,
)
from run_vlm_robustbench_reason50_img_token_steer_swap import (  # noqa: E402
    free_decode_img_steer,
    prefill_hs_image_tokens,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

OUT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_L16_probe"
)

CONFIGS = [
    {"name": "baseline", "mode": "baseline", "layer": None, "gamma": 0.0, "sigma": None},
    {
        "name": "last_token|L27|g2|σ160",
        "mode": "last_token",
        "layer": 27,
        "gamma": 2.0,
        "sigma": 160.0,
    },
    {
        "name": "img_tokens|L16|g2|σ160",
        "mode": "img_tokens",
        "layer": 16,
        "gamma": 2.0,
        "sigma": 160.0,
    },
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
            done.add((int(r["severity"]), r["aug"], int(r["index"]), r["config"]))
    return done


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(r)
    table = []
    base = by_cfg.get("baseline", [])
    base_acc = sum(r["correct"] for r in base) / len(base) if base else None
    for name in [c["name"] for c in CONFIGS]:
        rs = by_cfg.get(name, [])
        if not rs:
            continue
        n = len(rs)
        acc = sum(r["correct"] for r in rs) / n
        table.append(
            {
                "config": name,
                "n": n,
                "acc": round(acc, 4),
                "delta": round(acc - base_acc, 4) if base_acc is not None else None,
                "n_correct": sum(r["correct"] for r in rs),
            }
        )
    # by aug family-ish: top augs for img_tokens delta
    by_aug = {}
    for r in rows:
        by_aug.setdefault((r["aug"], int(r["severity"]), r["config"]), []).append(r["correct"])
    aug_delta = []
    pairs = {(a, s) for (a, s, _c) in by_aug}
    for aug, sev in pairs:
        b = by_aug.get((aug, sev, "baseline"))
        t = by_aug.get((aug, sev, "img_tokens|L16|g2|σ160"))
        if not (b and t):
            continue
        ba, ta = sum(b) / len(b), sum(t) / len(t)
        aug_delta.append(
            {
                "aug": aug,
                "severity": sev,
                "n": len(b),
                "baseline_acc": round(ba, 4),
                "img_tokens_acc": round(ta, 4),
                "delta": round(ta - ba, 4),
            }
        )
    aug_delta.sort(key=lambda x: x["delta"], reverse=True)
    return {
        "n_rows": len(rows),
        "overall": table,
        "baseline_acc": round(base_acc, 4) if base_acc is not None else None,
        "img_token_best_augs": aug_delta[:15],
        "img_token_worst_augs": list(reversed(aug_delta[-10:])) if aug_delta else [],
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--sample_seed", type=int, default=7)
    p.add_argument("--full", action="store_true", help="all sev×aug like top3 run")
    p.add_argument("--out_dir", type=Path, default=OUT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    work = build_work(args.full)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    idxs = select_reasoning_idxs(dataset, args.n, args.sample_seed)
    dump(args.out_dir / "sample_ids.json", {"n": len(idxs), "idxs": idxs, "sample_seed": args.sample_seed})
    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": "reason50 uncurated probe; img_tokens L16 g2 vs last_token L27 g2",
            "n_items": len(idxs),
            "n_work": len(work),
            "full": bool(args.full),
            "configs": CONFIGS,
            "curated_filter": False,
        },
    )

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(
        f"items={len(idxs)} work={len(work)} configs={len(CONFIGS)} "
        f"jobs≈{len(idxs)*len(work)*len(CONFIGS)} resume={len(done)}",
        flush=True,
    )

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for ii, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            cat = data["category"]
            l2 = data["L2-category"]
            answer = str(data["answer"]).strip().upper()
            prompt, _ = process_prompt_generic(data, ds_cfg, prompt_suffix)

            clean = data["image"]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)

            for sev, aug_name in work:
                need = [
                    c
                    for c in CONFIGS
                    if (sev, aug_name, mm_idx, c["name"]) not in done
                ]
                if not need:
                    continue
                try:
                    if aug_name == "none":
                        corrupted = clean
                    else:
                        params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                        augmenter = make_augmenter(aug_name, params, args.aug_seed)
                        corrupted = augmenter([clean], 0)[0]
                except Exception as e:
                    print(f"  SKIP {mm_idx} {aug_name} s{sev}: {e}", flush=True)
                    continue

                need_last = any(c["mode"] == "last_token" for c in need)
                need_img = any(c["mode"] == "img_tokens" for c in need)
                last_vec = None
                img_vecs = None
                img_pos = None

                if need_last or need_img:
                    # shared extra-noise image for both recipes (σ=160)
                    corrupted_plus = add_image_gaussian_noise(
                        corrupted,
                        160.0,
                        stable_seed(args.seed, "extraσ", mm_idx, aug_name, sev, 160),
                    )

                if need_last:
                    hs_n = prefill_hs(model, processor, corrupted, prompt, [27])
                    hs_np = prefill_hs(model, processor, corrupted_plus, prompt, [27])
                    last_vec = (hs_n[27] - hs_np[27]).contiguous()
                    del hs_n, hs_np

                if need_img:
                    hs_n, img_pos, _ = prefill_hs_image_tokens(
                        model, processor, corrupted, prompt, [16]
                    )
                    hs_np, pos2, _ = prefill_hs_image_tokens(
                        model, processor, corrupted_plus, prompt, [16]
                    )
                    if pos2.numel() != img_pos.numel() or not torch.equal(pos2, img_pos):
                        raise RuntimeError(f"img token mismatch {mm_idx} {aug_name}")
                    img_vecs = (hs_n[16] - hs_np[16]).contiguous()
                    del hs_n, hs_np

                for cfg in need:
                    if cfg["mode"] == "baseline":
                        raw = free_decode(
                            model, processor, corrupted, prompt, args.max_new_tokens
                        )
                    elif cfg["mode"] == "last_token":
                        inputs = build_chat_inputs(
                            model, processor, prompt, corrupted, answer=None
                        )
                        input_len = inputs["input_ids"].shape[1]
                        hk = MeanAddHook(last_vec, cfg["gamma"])
                        try:
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            out = model.generate(
                                **inputs,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False,
                            )
                        finally:
                            hk.detach()
                        raw = processor.decode(
                            out[0, input_len:], skip_special_tokens=True
                        ).strip()
                    else:
                        raw = free_decode_img_steer(
                            model,
                            processor,
                            corrupted,
                            prompt,
                            layer_modules,
                            cfg["layer"],
                            cfg["gamma"],
                            img_vecs,
                            img_pos,
                            args.max_new_tokens,
                        )

                    pred = extract_answer_letter(raw)
                    rec = {
                        "index": mm_idx,
                        "dataset_i": int(di),
                        "category": cat,
                        "L2-category": l2,
                        "severity": sev,
                        "aug": aug_name,
                        "config": cfg["name"],
                        "mode": cfg["mode"],
                        "answer": answer,
                        "pred": pred,
                        "correct": bool(pred == answer),
                        "raw": raw,
                        "n_img_tokens": int(img_pos.numel()) if img_pos is not None else None,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((sev, aug_name, mm_idx, cfg["name"]))
                    n_run += 1

                if n_run % 30 == 0:
                    elapsed = time.time() - t0
                    print(
                        f"  item {ii+1}/{len(idxs)} ran={n_run} "
                        f"{n_run/max(elapsed,1e-6):.2f}/s last={mm_idx}/{aug_name}/s{sev}",
                        flush=True,
                    )

            if (ii + 1) % 5 == 0 or ii == 0:
                summary = summarize(jsonl)
                dump(args.out_dir / "summary.json", summary)
                print(
                    f"--- checkpoint item {ii+1}/{len(idxs)} --- "
                    + " | ".join(
                        f"{r['config'].split('|')[0]}={r['acc']:.3f}"
                        for r in summary.get("overall", [])
                    ),
                    flush=True,
                )

    summary = summarize(jsonl)
    dump(args.out_dir / "summary.json", summary)
    print("\n=== OVERALL ===", flush=True)
    for r in summary["overall"]:
        print(
            f"  {r['config']:32s} acc={r['acc']:.4f} Δ={r['delta']:+.4f} "
            f"({r['n_correct']}/{r['n']})",
            flush=True,
        )
    print("\n=== img_tokens best augs ===", flush=True)
    for r in summary.get("img_token_best_augs", [])[:8]:
        print(
            f"  {r['aug']:20s} s{r['severity']}: {r['baseline_acc']:.3f}→{r['img_tokens_acc']:.3f} "
            f"Δ={r['delta']:+.3f}",
            flush=True,
        )
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
