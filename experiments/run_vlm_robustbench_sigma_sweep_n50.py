#!/usr/bin/env python3
"""Sweep extra-Gauss σ for v = h(noisy) - h(noisy+σ) on MMBench n=50.

Phase 1 (coarse): σ ∈ {80,160,240,320,400,480}
Phase 2 (fine): between top-2 coarse σ's with step 40 (a+40 … b-40)

Fixed steers: L26|g1 and L27|g1 (best noisy_m_noisyσ from prior search).
Inference always on VLM-RobustBench noisy image.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

NOISE_AUGS = ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"]
DEFAULT_STEERS = [
    {"layer": 26, "gamma": 1.0},
    {"layer": 27, "gamma": 1.0},
]
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_sigma_sweep_n50"
)


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)


@torch.no_grad()
def prefill(model, processor, image, prompt, need_hs, layers):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=need_hs, use_cache=False)
    logits = out.logits[0, -1].float().cpu()
    hs = None
    if need_hs:
        hs = {
            int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
            for L in layers
        }
    del out
    return logits, hs


def letter_forms(tokenizer, letter: str):
    forms = []
    seen = set()
    for c in [letter, f" {letter}", f"{letter}.", f" {letter}."]:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if ids and ids[0] not in seen:
            seen.add(ids[0])
            forms.append(ids[0])
    return forms


def pred_from_logits(logits, tokenizer, options):
    lp = F.log_softmax(logits.float(), dim=-1)
    letters = [k for k in "ABCD" if k in options]
    best = {L: float(max(lp[i].item() for i in letter_forms(tokenizer, L))) for L in letters}
    pred = max(best, key=best.get) if best else ""
    return {"pred": pred, "letter_logprob": best}


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=8) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def summarize_by_sigma(rows, steers, sigmas):
    """Aggregate per (sigma, config) and per sigma averaged over steers."""
    by = {}
    for r in rows:
        by.setdefault((r["sigma"], r["config"]), []).append(r)
    out = {"by_sigma_config": {}, "by_sigma": {}, "baseline": None}
    # baseline is sigma-independent (same noisy image)
    base_rs = [r for r in rows if r["config"] == "baseline"]
    # dedupe baseline by (aug,index) — may be repeated per sigma pass
    seen = set()
    base_unique = []
    for r in base_rs:
        k = (r["aug"], r["index"])
        if k in seen:
            continue
        seen.add(k)
        base_unique.append(r)
    if base_unique:
        bacc = float(np.mean([r["correct"] for r in base_unique]))
        out["baseline"] = {"n": len(base_unique), "acc": round(bacc, 4), "correct": int(sum(r["correct"] for r in base_unique))}
    for sigma in sigmas:
        out["by_sigma_config"][str(sigma)] = {}
        steer_accs = []
        for st in steers:
            name = f"noisy_m_noisyσ|L{st['layer']}|g{st['gamma']:g}"
            rs = by.get((sigma, name), [])
            if not rs:
                continue
            acc = float(np.mean([r["correct"] for r in rs]))
            row = {"n": len(rs), "acc": round(acc, 4), "correct": int(sum(r["correct"] for r in rs))}
            if out["baseline"]:
                row["delta_acc"] = round(acc - out["baseline"]["acc"], 4)
            out["by_sigma_config"][str(sigma)][name] = row
            steer_accs.append(acc)
        if steer_accs:
            mean_acc = float(np.mean(steer_accs))
            best_acc = float(np.max(steer_accs))
            entry = {
                "mean_steer_acc": round(mean_acc, 4),
                "best_steer_acc": round(best_acc, 4),
                "n_steers": len(steer_accs),
            }
            if out["baseline"]:
                entry["delta_mean"] = round(mean_acc - out["baseline"]["acc"], 4)
                entry["delta_best"] = round(best_acc - out["baseline"]["acc"], 4)
            out["by_sigma"][str(sigma)] = entry
    # rank sigmas by delta_best then delta_mean
    ranked = sorted(
        out["by_sigma"].items(),
        key=lambda kv: (kv[1].get("delta_best", -999), kv[1].get("delta_mean", -999)),
        reverse=True,
    )
    out["ranked_sigmas"] = [{"sigma": float(s), **d} for s, d in ranked]
    return out


def run_phase(args, model, processor, layer_modules, dataset, idxs, prompt_suffix, ds_cfg, tok,
              sigmas, steers, jsonl: Path, phase: str):
    layers = sorted({s["layer"] for s in steers})
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0}] + [
        {"name": f"noisy_m_noisyσ|L{s['layer']}|g{s['gamma']:g}", "layer": s["layer"], "gamma": s["gamma"]}
        for s in steers
    ]
    # load done for this phase
    done = set()
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("phase") != phase:
                    continue
                done.add((r["sigma"], r["aug"], r["index"], r["config"]))

    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("phase") == phase:
                        rows.append(r)

    t0 = time.time()
    n_run = 0
    mode = "a" if jsonl.exists() else "w"
    with jsonl.open(mode) as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)
            options = {
                L: data[L]
                for L in "ABCD"
                if data.get(L) and str(data.get(L)).lower() not in ("nan", "none", "")
            }
            answer = str(data["answer"]).strip().upper()

            for aug_name in args.augs:
                params = vr_aug.get_aug_params(aug_name, args.severity)
                augmenter = make_augmenter(aug_name, params, args.aug_seed)
                noisy = augmenter([clean], j)[0]

                # baseline once per (aug, index) — store under each sigma key for simplicity
                # Actually compute baseline once, write for each sigma missing it
                need_base_any = any(
                    (float(sig), aug_name, mm_idx, "baseline") not in done for sig in sigmas
                )
                base_sc = None
                if need_base_any or any(
                    (float(sig), aug_name, mm_idx, c["name"]) not in done
                    for sig in sigmas
                    for c in configs
                    if c["name"] != "baseline"
                ):
                    logits_n, hs_n_base = prefill(model, processor, noisy, prompt, True, layers)
                    base_sc = pred_from_logits(logits_n, tok, options)
                    # keep hs_n for first sigma; recompute per sigma only noisy_plus differs
                    # Actually hs_n is same for all sigma — reuse
                    hs_n = hs_n_base
                else:
                    continue

                for sigma in sigmas:
                    sigma = float(sigma)
                    need = [
                        c
                        for c in configs
                        if (sigma, aug_name, mm_idx, c["name"]) not in done
                    ]
                    if not need:
                        continue

                    noisy_plus = add_image_gaussian_noise(
                        noisy,
                        sigma,
                        stable_seed(args.seed, "extraσ", mm_idx, aug_name, args.severity, int(sigma)),
                    )
                    _, hs_np = prefill(model, processor, noisy_plus, prompt, True, layers)
                    vecs = {L: (hs_n[L] - hs_np[L]).contiguous() for L in layers}

                    for cfg in need:
                        if cfg["name"] == "baseline":
                            sc = base_sc
                        else:
                            hooks = []
                            try:
                                hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                hooks.append(hk)
                                logits_s, _ = prefill(model, processor, noisy, prompt, False, layers)
                                sc = pred_from_logits(logits_s, tok, options)
                            finally:
                                for h in hooks:
                                    h.detach()
                        rec = {
                            "phase": phase,
                            "sigma": sigma,
                            "sample_i": j,
                            "index": mm_idx,
                            "aug": aug_name,
                            "severity": args.severity,
                            "config": cfg["name"],
                            "layer": cfg["layer"],
                            "gamma": cfg["gamma"],
                            "answer": answer,
                            "pred": sc["pred"],
                            "correct": sc["pred"] == answer,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        rows.append(rec)
                        done.add((sigma, aug_name, mm_idx, cfg["name"]))
                        n_run += 1
                    del hs_np
                del hs_n, logits_n
                torch.cuda.empty_cache()

            if (j + 1) % 5 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  [{phase}] sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(args.out_dir / f"summary_{phase}.json", summarize_by_sigma(rows, steers, sigmas))

    summary = summarize_by_sigma(rows, steers, sigmas)
    dump(args.out_dir / f"summary_{phase}.json", summary)
    return summary, rows


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--augs", nargs="+", default=NOISE_AUGS)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--coarse_sigmas", nargs="+", type=float, default=[80, 160, 240, 320, 400, 480])
    p.add_argument("--fine_step", type=float, default=40.0)
    p.add_argument("--verify_free", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))

    steers = DEFAULT_STEERS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump(
        args.out_dir / "run_config.json",
        {
            "vector": "h(noisy)-h(noisy+sigma) on noisy",
            "steers": steers,
            "coarse_sigmas": args.coarse_sigmas,
            "fine_step": args.fine_step,
            "n": args.n,
            "severity": args.severity,
            "augs": args.augs,
            "scoring": "letter_logprob",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    rng = np.random.default_rng(args.sample_seed)
    idxs = sorted(rng.choice(len(dataset), size=args.n, replace=False).tolist())
    print(f"n={len(idxs)} coarse_sigmas={args.coarse_sigmas}", flush=True)

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    tok = processor.tokenizer
    layer_modules = get_layers(model)

    jsonl = args.out_dir / "pair_results_letter.jsonl"
    print("\n=== PHASE 1: coarse sigma sweep ===", flush=True)
    coarse_sum, _ = run_phase(
        args, model, processor, layer_modules, dataset, idxs, prompt_suffix, ds_cfg, tok,
        args.coarse_sigmas, steers, jsonl, phase="coarse",
    )
    print("COARSE RANKED:", json.dumps(coarse_sum.get("ranked_sigmas"), indent=2), flush=True)

    ranked = coarse_sum.get("ranked_sigmas") or []
    if len(ranked) < 2:
        print("Need >=2 coarse sigmas with results", flush=True)
        print("DONE", args.out_dir, flush=True)
        return

    top2 = sorted([ranked[0]["sigma"], ranked[1]["sigma"]])
    a, b = top2[0], top2[1]
    fine = []
    s = a + args.fine_step
    while s < b - 1e-9:
        fine.append(float(s))
        s += args.fine_step
    # unique; drop values already evaluated in coarse (optional re-use via summary merge)
    fine = sorted({round(x, 1) for x in fine})
    print(f"TOP2 a={a} b={b}; fine grid (step {args.fine_step}): {fine}", flush=True)
    dump(
        args.out_dir / "phase2_plan.json",
        {"top2_sigmas": [a, b], "fine_sigmas": fine, "step": args.fine_step,
         "coarse_ranked": ranked},
    )
    print(f"\n=== PHASE 2: fine sweep a={a} b={b} step={args.fine_step} -> {fine} ===", flush=True)

    if fine:
        fine_sum, _ = run_phase(
            args, model, processor, layer_modules, dataset, idxs, prompt_suffix, ds_cfg, tok,
            fine, steers, jsonl, phase="fine",
        )
        print("FINE RANKED:", json.dumps(fine_sum.get("ranked_sigmas"), indent=2), flush=True)
    else:
        fine_sum = {"ranked_sigmas": []}
        print("No fine sigmas between a and b (adjacent coarse).", flush=True)

    # merge ranking across all sigmas tested
    all_rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))
    all_sigmas = sorted(set(r["sigma"] for r in all_rows))
    final = summarize_by_sigma(all_rows, steers, all_sigmas)
    dump(args.out_dir / "summary_final.json", final)
    print("\n=== FINAL SIGMA RANKING ===", flush=True)
    for row in final.get("ranked_sigmas", []):
        print(
            f"  σ={row['sigma']:g}  Δbest={row.get('delta_best',0):+.4f}  "
            f"Δmean={row.get('delta_mean',0):+.4f}  best_acc={row['best_steer_acc']:.4f}",
            flush=True,
        )
    if final.get("ranked_sigmas"):
        best = final["ranked_sigmas"][0]
        print(f"\nBEST_SIGMA={best['sigma']}", flush=True)

    # optional free-decode verify top-2 overall sigmas
    if args.verify_free and final.get("ranked_sigmas"):
        top_sig = [final["ranked_sigmas"][0]["sigma"]]
        if len(final["ranked_sigmas"]) > 1:
            top_sig.append(final["ranked_sigmas"][1]["sigma"])
        print(f"\nFree-decode verify sigmas={top_sig}", flush=True)
        vjsonl = args.out_dir / "pair_results_verify_free.jsonl"
        if vjsonl.exists():
            vjsonl.unlink()
        vrows = []
        with vjsonl.open("w") as fout:
            for j, di in enumerate(idxs):
                data = dataset[int(di)]
                mm_idx = int(data["index"])
                prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
                clean = images[0]
                if not isinstance(clean, Image.Image):
                    clean = Image.open(clean).convert("RGB")
                else:
                    clean = clean.convert("RGB")
                clean = resize_max(clean, args.max_side)
                answer = str(data["answer"]).strip().upper()
                for aug_name in args.augs:
                    params = vr_aug.get_aug_params(aug_name, args.severity)
                    augmenter = make_augmenter(aug_name, params, args.aug_seed)
                    noisy = augmenter([clean], j)[0]
                    # baseline
                    text_b = free_decode(model, processor, noisy, prompt)
                    pred_b = extract_answer_letter(text_b)
                    fout.write(json.dumps({
                        "sigma": None, "aug": aug_name, "index": mm_idx,
                        "config": "baseline", "answer": answer,
                        "pred": pred_b, "correct": bool(pred_b) and pred_b == answer,
                        "response": text_b,
                    }) + "\n")
                    vrows.append({"config": "baseline", "correct": bool(pred_b) and pred_b == answer, "aug": aug_name})
                    _, hs_n = prefill(model, processor, noisy, prompt, True, sorted({s["layer"] for s in steers}))
                    for sigma in top_sig:
                        noisy_plus = add_image_gaussian_noise(
                            noisy, sigma,
                            stable_seed(args.seed, "extraσ", mm_idx, aug_name, args.severity, int(sigma)),
                        )
                        _, hs_np = prefill(model, processor, noisy_plus, prompt, True, sorted({s["layer"] for s in steers}))
                        vecs = {L: (hs_n[L] - hs_np[L]).contiguous() for L in hs_n}
                        for st in steers:
                            name = f"noisy_m_noisyσ|L{st['layer']}|g{st['gamma']:g}|σ{sigma:g}"
                            hooks = []
                            try:
                                hk = MeanAddHook(vecs[st["layer"]], st["gamma"])
                                hk.attach(layer_modules[st["layer"] - 1])
                                hooks.append(hk)
                                text = free_decode(model, processor, noisy, prompt)
                            finally:
                                for h in hooks:
                                    h.detach()
                            pred = extract_answer_letter(text)
                            rec = {
                                "sigma": sigma, "aug": aug_name, "index": mm_idx,
                                "config": name, "answer": answer,
                                "pred": pred, "correct": bool(pred) and pred == answer,
                                "response": text,
                            }
                            fout.write(json.dumps(rec) + "\n")
                            vrows.append(rec)
                if (j + 1) % 10 == 0:
                    print(f"  verify {j+1}/{len(idxs)}", flush=True)
                torch.cuda.empty_cache()
        # summarize verify
        from collections import defaultdict
        by = defaultdict(list)
        for r in vrows:
            by[r["config"]].append(r)
        vsum = {}
        for k, rs in by.items():
            acc = float(np.mean([r["correct"] for r in rs]))
            vsum[k] = {"n": len(rs), "acc": round(acc, 4)}
        dump(args.out_dir / "summary_verify_free.json", vsum)
        print("VERIFY:", json.dumps(vsum, indent=2), flush=True)

    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
