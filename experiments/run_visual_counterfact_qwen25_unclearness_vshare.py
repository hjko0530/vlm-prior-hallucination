#!/usr/bin/env python3
"""Qwen2.5-VL-7B copy of unclearness-matched purer-v (same 5 pairs / protocol as Qwen3)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_visual_counterfact_qwen3_seedK_mean import (
    G_SIGMA,
    add_noise,
    last_token_hs,
    load_rows,
    make_prompt,
    pure_gauss,
    score_cf,
    stable_seed,
    vec,
    cos,
)
from run_visual_counterfact_qwen3_unclearness_vshare import (
    BLUR_GRID,
    IDS,
    K,
    PAD_GRID,
    PIX_GRID,
    apply_blur,
    first_fail,
    resize_pad_center,
    resize_pad_random,
)

HERE = Path(__file__).resolve().parent
QWEN25 = HERE.parent / "Qwen2.5-VL-7B-Instruct"
OUT = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_unclearness_vshare"
LAYERS = [15, 19, 20, 21]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_rows(IDS)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "1"))
    print("Qwen2.5-VL-7B ids", IDS, "K", K, "layers", LAYERS, "cuda", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(QWEN25), torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    processor = AutoProcessor.from_pretrained(str(QWEN25))
    model.eval()

    results = []
    for rec in pairs:
        rid, obj, wk, cf = rec["row_idx"], rec["object"], rec["wk"], rec["cf"]
        prompt = make_prompt(obj)
        im0 = rec["im_cf"]
        print(f"\n======== {rid} {obj} wk={wk} cf={cf} ========", flush=True)
        sc0 = score_cf(model, processor, im0, prompt, wk, cf)
        h0 = last_token_hs(model, processor, im0, prompt)
        imG = pure_gauss(im0.size, G_SIGMA, stable_seed("gauss", rid, G_SIGMA))
        hG = last_token_hs(model, processor, imG, prompt)
        print(f"  clear cf_ok={sc0['cf_ok']} m={sc0['margin']:.2f}  hs_len={len(h0)}", flush=True)

        sig_n, _, prev_s = first_fail(
            PIX_GRID,
            lambda s: add_noise(im0, s, stable_seed("thr_pix", rid, s)),
            model, processor, prompt, wk, cf, "pix",
        )
        r_n, _, prev_r = first_fail(
            BLUR_GRID,
            lambda r: apply_blur(im0, r),
            model, processor, prompt, wk, cf, "blur",
        )
        n_n, _, prev_n = first_fail(
            PAD_GRID,
            lambda n: resize_pad_center(im0, n, stable_seed("thr_pad", rid, n)),
            model, processor, prompt, wk, cf, "pad",
        )
        print(f"  THRESH pix={sig_n} (last_ok {prev_s}) blur={r_n} (last_ok {prev_r}) pad={n_n} (last_ok {prev_n})", flush=True)

        mus = {}
        if sig_n is not None:
            acc = {L: [] for L in LAYERS}
            n_ok = 0
            for k in range(K):
                im = add_noise(im0, sig_n, stable_seed("v_pix", rid, sig_n, k))
                hk = last_token_hs(model, processor, im, prompt)
                if k < 5 or k % 10 == 0:
                    sc = score_cf(model, processor, im, prompt, wk, cf)
                    n_ok += int(sc["cf_ok"])
                    print(f"  pix50 k={k} ok={sc['cf_ok']} m={sc['margin']:.2f}", flush=True)
                for L in LAYERS:
                    acc[L].append(vec(hk, L) - vec(hG, L))
            mus["pix"] = {L: np.mean(acc[L], 0) for L in LAYERS}
            mus["pix_singles"] = {L: np.stack(acc[L]) for L in LAYERS}
            print(f"  pix50 scored_ok~ {n_ok}", flush=True)
        if n_n is not None:
            acc = {L: [] for L in LAYERS}
            n_ok = 0
            for k in range(K):
                im = resize_pad_random(im0, n_n, stable_seed("v_pad", rid, n_n, k))
                hk = last_token_hs(model, processor, im, prompt)
                if k < 5 or k % 10 == 0:
                    sc = score_cf(model, processor, im, prompt, wk, cf)
                    n_ok += int(sc["cf_ok"])
                    print(f"  pad50 k={k} ok={sc['cf_ok']} m={sc['margin']:.2f}", flush=True)
                for L in LAYERS:
                    acc[L].append(vec(hk, L) - vec(hG, L))
            mus["pad"] = {L: np.mean(acc[L], 0) for L in LAYERS}
            mus["pad_singles"] = {L: np.stack(acc[L]) for L in LAYERS}
            print(f"  pad50 scored_ok~ {n_ok}", flush=True)
        if r_n is not None:
            im = apply_blur(im0, r_n)
            hk = last_token_hs(model, processor, im, prompt)
            scb = score_cf(model, processor, im, prompt, wk, cf)
            mus["blur"] = {L: vec(hk, L) - vec(hG, L) for L in LAYERS}
            print(f"  blur single ok={scb['cf_ok']} m={scb['margin']:.2f}", flush=True)

        v0 = {L: vec(h0, L) - vec(hG, L) for L in LAYERS}
        row = {
            "row_idx": rid,
            "object": obj,
            "wk": wk,
            "cf": cf,
            "clear_ok": sc0["cf_ok"],
            "thr_pix": sig_n,
            "thr_blur": r_n,
            "thr_pad": n_n,
            "last_ok_pix": prev_s,
            "last_ok_blur": prev_r,
            "last_ok_pad": prev_n,
            "layers": {},
        }
        for L in LAYERS:
            names = [n for n in ("pix", "pad", "blur") if n in mus]
            block = {"cos_to_h0": {}, "cos_between": {}, "paircos_singles": {}}
            for n in names:
                block["cos_to_h0"][n] = float(cos(mus[n][L], v0[L]))
            for a, b in (("pix", "pad"), ("pix", "blur"), ("pad", "blur")):
                if a in mus and b in mus:
                    block["cos_between"][f"{a}-{b}"] = float(cos(mus[a][L], mus[b][L]))
            for n in ("pix", "pad"):
                if f"{n}_singles" in mus:
                    X = mus[f"{n}_singles"][L]
                    cs = [cos(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))]
                    block["paircos_singles"][n] = float(np.mean(cs))
            row["layers"][str(L)] = block
        results.append(row)
        Lrep = str(LAYERS[-1])
        print(f"  cos L{Lrep}", row["layers"][Lrep], flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# Qwen2.5-VL-7B · unclearness-matched purer v (onset of CF fail)\n",
        f"Same 5 pairs as Qwen3 · K={K} pix seeds / random pad locs · blur 50-mean skipped.\n",
        f"layers={LAYERS}\n",
    ]
    lines.append("\n## thresholds\n")
    lines.append("| pair | last OK σ | **fail σ** | last OK r | **fail r** | last OK n | **fail n** |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        lines.append(
            f"| {r['row_idx']} {r['object']} | {r['last_ok_pix']} | {r['thr_pix']} | "
            f"{r['last_ok_blur']} | {r['thr_blur']} | {r['last_ok_pad']} | {r['thr_pad']} |"
        )
    for L in LAYERS:
        lines.append(f"\n## L{L} cosine of purer v\n")
        lines.append("| pair | pix–pad | pix–blur | pad–blur | pix→h0 | pad→h0 | blur→h0 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        xs = {"pix-pad": [], "pix-blur": [], "pad-blur": []}
        for r in results:
            b = r["layers"][str(L)]
            cb, c0 = b["cos_between"], b["cos_to_h0"]

            def fmt(d, k):
                return f"{d[k]:.3f}" if k in d else "—"

            lines.append(
                f"| {r['row_idx']} {r['object']} | {fmt(cb,'pix-pad')} | {fmt(cb,'pix-blur')} | {fmt(cb,'pad-blur')} | "
                f"{fmt(c0,'pix')} | {fmt(c0,'pad')} | {fmt(c0,'blur')} |"
            )
            for k in xs:
                if k in cb:
                    xs[k].append(cb[k])
        lines.append(
            "| **mean** | "
            + " | ".join(f"{np.mean(xs[k]):.3f}" if xs[k] else "—" for k in ("pix-pad", "pix-blur", "pad-blur"))
            + " | | | |"
        )
    (OUT / "unclearness_vshare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
