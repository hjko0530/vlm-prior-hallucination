#!/usr/bin/env python3
"""Same-σ, K noise seeds: is δ separable, and is mean_k(hσ^k − hG) purer vision?

Uses CF images only. Sigmas where baseline CF is often right (160) vs mixed (320)
vs often wrong (480).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_color_logprob import build_inputs, score_color_teacher_forced  # noqa: E402

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

QWEN3 = Path(os.environ.get("MODEL_PATH", HERE.parent / "models" / "Qwen3-VL-8B-Instruct"))
PARQUET = HERE / "Visual-Counterfact" / "data" / "color-00000-of-00001.parquet"
BASELINE = HERE / "unclear_experiments_qwen3" / "visual_counterfact_noisy_minus_gauss" / "pair_results.jsonl"
OUT = HERE / "unclear_experiments_qwen3" / "visual_counterfact_seedK_mean"
LAYERS = [20, 27, 31]
SIGMAS = [160, 320, 480]
K = 8
MAX_SIDE = 768
G_SIGMA = 480.0


def stable_seed(*parts) -> int:
    text = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**31)


def parse_color(x) -> str:
    if isinstance(x, (list, tuple)):
        return str(x[0]).strip().lower()
    s = str(x).strip()
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)):
            return str(v[0]).strip().lower()
    except Exception:
        pass
    return s.lower()


def decode_image(cell) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            return Image.open(cell["path"]).convert("RGB")
    raise TypeError(type(cell))


def resize_max(im: Image.Image, max_side=MAX_SIDE) -> Image.Image:
    w, h = im.size
    m = max(w, h)
    if m <= max_side:
        return im
    scale = max_side / float(m)
    return im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)


def add_noise(im: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(im.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def pure_gauss(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def make_prompt(obj: str) -> str:
    return f"Look at the image carefully. What color is this {obj}? Answer with one color word."


def last_token_hs(model, processor, image, prompt):
    inputs = build_inputs(model, processor, image, prompt)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0, -1, :].detach().float().cpu() for h in out.hidden_states])
    return hs


def score_cf(model, processor, image, prompt, wk: str, cf: str):
    res = score_color_teacher_forced(model, processor, image, prompt, [wk, cf])
    lp_wk = float(res[wk]["logprob"])
    lp_cf = float(res[cf]["logprob"])
    return {"lp_wk": lp_wk, "lp_cf": lp_cf, "cf_ok": lp_cf > lp_wk, "margin": lp_cf - lp_wk}


def pick_ids(n_ok=6, n_fail=6):
    by = {}
    for line in BASELINE.read_text().splitlines():
        r = json.loads(line)
        if r["split"] == "color" and r["config"] == "baseline":
            by.setdefault(int(r["row_idx"]), {})[int(r["sigma"])] = bool(r["cf_ok"])
    ok480 = [i for i, d in by.items() if d.get(0) and d.get(480)]
    fail480 = [i for i, d in by.items() if d.get(160) and not d.get(480)]
    ids = ok480[:n_ok] + fail480[:n_fail]
    return ids, {i: by[i] for i in ids}


def load_rows(ids):
    table = pq.read_table(PARQUET)
    all_rows = table.to_pylist()
    out = []
    for i in ids:
        r = all_rows[i]
        out.append(
            {
                "row_idx": i,
                "object": r["object"],
                "wk": parse_color(r["correct_answer"]),
                "cf": parse_color(r["incorrect_answer"]),
                "im_cf": resize_max(decode_image(r["counterfact_image"])),
            }
        )
    return out


def vec(hs, L):
    return np.ascontiguousarray(hs[L].numpy().astype(np.float64).squeeze())


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids, base_ok = pick_ids()
    print("ids", ids, flush=True)
    print("hist cf_ok", {i: base_ok[i] for i in ids}, flush=True)
    pairs = load_rows(ids)
    (OUT / "run_meta.json").write_text(
        json.dumps({"ids": ids, "K": K, "sigmas": SIGMAS, "layers": LAYERS, "baseline_cf_ok": base_ok}, indent=2)
    )

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "1"))
    print("loading", QWEN3, "cuda", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN3), torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=None
    )
    processor = AutoProcessor.from_pretrained(str(QWEN3), trust_remote_code=False)
    model.eval()

    records = []
    hs_dump = {}
    for rec in pairs:
        rid = rec["row_idx"]
        obj, wk, cf = rec["object"], rec["wk"], rec["cf"]
        prompt = make_prompt(obj)
        im0 = rec["im_cf"]
        print(f"\n=== pair {rid} {obj} wk={wk} cf={cf} ===", flush=True)
        h0 = last_token_hs(model, processor, im0, prompt)
        sc0 = score_cf(model, processor, im0, prompt, wk, cf)
        g_seed = stable_seed("gauss", rid, G_SIGMA)
        imG = pure_gauss(im0.size, G_SIGMA, g_seed)
        hG = last_token_hs(model, processor, imG, prompt)
        scG = score_cf(model, processor, imG, prompt, wk, cf)
        hs_dump[rid] = {"h0": h0, "hG": hG, "by_sigma": {}}
        print(f"  clear cf_ok={sc0['cf_ok']} margin={sc0['margin']:.2f} | gauss cf_ok={scG['cf_ok']} m={scG['margin']:.2f}", flush=True)

        for sigma in SIGMAS:
            Xs = {L: [] for L in LAYERS}
            scores = []
            hs_dump[rid]["by_sigma"][sigma] = []
            for k in range(K):
                seed = stable_seed("pix", rid, sigma, k)
                im = add_noise(im0, sigma, seed)
                hk = last_token_hs(model, processor, im, prompt)
                sc = score_cf(model, processor, im, prompt, wk, cf)
                scores.append(sc)
                hs_dump[rid]["by_sigma"][sigma].append(hk)
                for L in LAYERS:
                    Xs[L].append(vec(hk, L) - vec(hG, L))
                print(f"  σ{sigma} k={k} cf_ok={sc['cf_ok']} m={sc['margin']:.2f}", flush=True)

            v0 = {L: vec(h0, L) - vec(hG, L) for L in LAYERS}
            row = {
                "row_idx": rid,
                "object": obj,
                "wk": wk,
                "cf": cf,
                "sigma": sigma,
                "clear_cf_ok": sc0["cf_ok"],
                "gauss_cf_ok": scG["cf_ok"],
                "seed_cf_ok": [bool(s["cf_ok"]) for s in scores],
                "seed_margin": [float(s["margin"]) for s in scores],
                "frac_cf_ok": float(np.mean([s["cf_ok"] for s in scores])),
                "layers": {},
            }
            for L in LAYERS:
                X = np.stack(Xs[L])  # K × d
                mu = X.mean(0)
                dlt = X - mu
                v = v0[L]
                pair_cos = []
                for i in range(K):
                    for j in range(i + 1, K):
                        pair_cos.append(cos(X[i], X[j]))
                # residual PCA
                if K >= 2:
                    dc = dlt - dlt.mean(0, keepdims=True)
                    evals = np.linalg.eigvalsh(dc @ dc.T / max(K - 1, 1))
                    evals = np.clip(np.sort(evals)[::-1], 0, None)
                    ev_frac = evals / (evals.sum() + 1e-12)
                else:
                    ev_frac = np.array([1.0])
                rms_d = float(np.sqrt(np.mean(np.sum(dlt**2, 1))))
                row["layers"][str(L)] = {
                    "cos_single_mean": float(np.mean([cos(X[k], v) for k in range(K)])),
                    "cos_single_std": float(np.std([cos(X[k], v) for k in range(K)])),
                    "cos_meanK": float(cos(mu, v)),
                    "rel_delta": float(rms_d / (np.linalg.norm(mu) + 1e-12)),
                    "pair_cos": float(np.mean(pair_cos)),
                    "delta_pc1_frac": float(ev_frac[0]),
                    "delta_rank90": int(np.searchsorted(np.cumsum(ev_frac), 0.90) + 1),
                    "n_mu": float(np.linalg.norm(mu)),
                    "n_v0": float(np.linalg.norm(v)),
                    "scale_mu_over_v0": float(np.linalg.norm(mu) / (np.linalg.norm(v) + 1e-12)),
                }
            records.append(row)

    torch.save(hs_dump, OUT / "hs_seedK.pt")
    (OUT / "per_pair.json").write_text(json.dumps(records, indent=2))

    # summary tables
    lines = [
        "# K-seed mean at fixed σ (CF images)\n",
        f"K={K}, sigmas={SIGMAS}, layers={LAYERS}, n={len(ids)}\n",
        "rel_δ = rms_k ||(hσ^k−hG)−μ|| / ||μ||. cos vs true whole vision (h0−hG).\n",
        "If mean is purer: cos_meanK > cos_single. If δ is a separate noise: rel_δ>0 and pairwise cos<1.\n",
    ]
    by_sig = {}
    for r in records:
        by_sig.setdefault(r["sigma"], []).append(r)
    for sigma in SIGMAS:
        rs = by_sig[sigma]
        lines.append(f"\n## σ={sigma}  mean frac seeds CF-ok = {np.mean([r['frac_cf_ok'] for r in rs]):.2f}\n")
        lines.append("| L | cos 1-seed | cos mean_K | Δcos | rel_δ | pair-cos(Xk,Xj) | δ pc1 | CF-ok flip? |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        n_flip = sum(1 for r in rs if 0 < r["frac_cf_ok"] < 1)
        for L in LAYERS:
            c1 = np.mean([r["layers"][str(L)]["cos_single_mean"] for r in rs])
            cm = np.mean([r["layers"][str(L)]["cos_meanK"] for r in rs])
            rel = np.mean([r["layers"][str(L)]["rel_delta"] for r in rs])
            pc = np.mean([r["layers"][str(L)]["pair_cos"] for r in rs])
            p1 = np.mean([r["layers"][str(L)]["delta_pc1_frac"] for r in rs])
            lines.append(
                f"| L{L} | {c1:.3f} | {cm:.3f} | {cm-c1:+.3f} | {rel:.3f} | {pc:.3f} | {p1:.2f} | {n_flip}/{len(rs)} pairs |"
            )
        # split still-right vs already-wrong on historical baseline
        lines.append("\nPer pair CF-ok across K seeds (this run):\n")
        for r in rs:
            bits = "".join("✓" if x else "✗" for x in r["seed_cf_ok"])
            lines.append(f"- id {r['row_idx']} {r['object']}: {bits}  ({r['frac_cf_ok']:.2f})")
    (OUT / "seedK_mean.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
