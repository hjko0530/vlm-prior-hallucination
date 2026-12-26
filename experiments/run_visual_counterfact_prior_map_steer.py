#!/usr/bin/env python3
"""
Prior-extracting map M, then pair-specific visual residual.

Motivation
----------
Color CF/WK are not antipodal (red vs purple ≠ ±v). Size roughly is.
So do not force visual evidence onto one signed axis. Instead:

  h ≈ prior + visual_pair
  M h ≈ language prior  (shared by h_WK, h_CF; aligned with h_noimg)
  visual = h - M h      (free direction per image / pair)

Fit (train objects, per layer), two Ms:
  1) projector: PCA on h_noimg, M = Π_k
  2) reduced-rank regression: low-rank M with M h_img ≈ h_noimg
     on both WK and CF images (invariance + calibration)

Intervention:
  h' = M h + γ (h - M h) = γ h + (1-γ) M h
  γ=0 freeze to prior, γ=1 identity, γ>1 amplify visual residual
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from run_h_analyze_red_apple import build_chat_inputs  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_DECOMP,
    DEFAULT_MODEL,
    add_shared_noise,
    choose_splits,
    decode_image,
    get_layers,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    score_answers,
    stable_seed,
)

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_prior_map_steer"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--decomp_dir", type=Path, default=DEFAULT_DECOMP)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument("--layers", nargs="+", type=int, default=[16, 18, 20, 24, 28])
    p.add_argument("--ranks", nargs="+", type=int, default=[8, 16, 32])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.0, 2.0, 3.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 160, 240, 320])
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--n_test_per_split", type=int, default=32)
    p.add_argument("--n_train_max", type=int, default=120)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--extract_only", action="store_true")
    return p.parse_args()


def layer_index(ell: int) -> int:
    # hidden_states: 0=embed ... 28=final
    return ell


@torch.no_grad()
def last_token_hs(model, processor, image, prompt) -> torch.Tensor:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = torch.stack([h[0, -1, :].detach().float().cpu() for h in out.hidden_states], 0)
    del out, inputs
    return hs


def fit_projector(H_no: np.ndarray, rank: int) -> np.ndarray:
    mu = H_no.mean(0)
    Xc = H_no - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[: min(rank, Vt.shape[0])]  # [k,d]
    # affine projector: Π(h-μ)+μ  encoded as linear on [h;1] is messy;
    # store P and mu; apply Π(h-μ)+μ at runtime.
    return {"kind": "projector", "P": P.astype(np.float32), "mu": mu.astype(np.float32)}


def fit_rrr(H_img: np.ndarray, H_tgt: np.ndarray, rank: int, ridge: float) -> dict:
    """Low-rank M: M h ≈ target, h/target rows [n,d]."""
    X = H_img.astype(np.float64)
    Y = H_tgt.astype(np.float64)
    d = X.shape[1]
    xtx = X.T @ X + ridge * np.eye(d)
    xty = X.T @ Y
    # solve X^T X M^T = X^T Y  => M^T = (X^T X)^{-1} X^T Y  if M h = h @ M.T? 
    # Column convention: m(h) = M @ h, rows stored. For row vectors r, m = r @ M.T
    # Y^T ≈ M X^T  => M ≈ Y^T X (X^T X)^{-1}
    M_full = np.linalg.solve(xtx, xty).T  # d×d, M @ h_col
    U, S, Vt = np.linalg.svd(M_full, full_matrices=False)
    k = min(rank, U.shape[0])
    M = (U[:, :k] * S[:k]) @ Vt[:k]
    return {"kind": "rrr", "M": M.astype(np.float32)}


def apply_M(spec: dict, h: np.ndarray) -> np.ndarray:
    if spec["kind"] == "projector":
        P, mu = spec["P"], spec["mu"]
        c = h - mu
        return (c @ P.T) @ P + mu
    return spec["M"] @ h


def apply_M_torch(spec: dict, h: torch.Tensor) -> torch.Tensor:
    # h: [d]
    if spec["kind"] == "projector":
        P = torch.from_numpy(spec["P"]).to(device=h.device, dtype=h.dtype)
        mu = torch.from_numpy(spec["mu"]).to(device=h.device, dtype=h.dtype)
        c = h - mu
        return (c @ P.T) @ P + mu
    M = torch.from_numpy(spec["M"]).to(device=h.device, dtype=h.dtype)
    return M @ h


class PriorMapHook:
    """h <- M h + gamma * (h - M h) on last token."""

    def __init__(self, spec: dict, gamma: float):
        self.spec = spec
        self.gamma = float(gamma)
        self.handle = None

    def fn(self, module, inputs, output):
        wrap = isinstance(output, tuple)
        h = output[0] if wrap else output
        if h.shape[1] < 16:
            return output
        h = h.clone()
        tok = h[:, -1, :].float()
        prior = torch.stack([apply_M_torch(self.spec, tok[i]) for i in range(tok.shape[0])])
        vis = tok - prior
        h[:, -1, :] = (prior + self.gamma * vis).to(h.dtype)
        return (h,) + output[1:] if wrap else h

    def attach(self, layer_module):
        self.handle = layer_module.register_forward_hook(self.fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


def cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    args = parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hs_dir = args.out_dir / "hs_triples"
    hs_dir.mkdir(exist_ok=True)
    (args.out_dir / "meta.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2)
    )

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)

    # ---- extract triples ----
    all_ex = {}
    for split in args.splits:
        examples = load_dataset_examples(args.dataset, split)
        available = [
            ex
            for ex in examples
            if (args.decomp_dir / "clean_pair_deltas" / f"{split}__{ex['row_idx']:05d}.pt").exists()
        ]
        train_ex, test_ex = choose_splits(
            available, args.n_test_per_split, args.n_train_max, args.seed + hash(split) % 1000
        )
        all_ex[split] = {"train": train_ex, "test": test_ex}
        print(f"{split}: train={len(train_ex)} test={len(test_ex)}", flush=True)
        for role, bucket in (("train", train_ex), ("test", test_ex)):
            for ex in bucket:
                dest = hs_dir / f"{split}__{ex['row_idx']:05d}.pt"
                if dest.exists():
                    continue
                prompt = make_prompt(
                    split, ex["object"], ex["wk_answer"], ex["cf_answer"], ex["row_idx"], args.seed
                )
                orig, cfimg = resize_pair(
                    decode_image(ex["original_image"]),
                    decode_image(ex["counterfact_image"]),
                    args.max_side,
                )
                h_no = last_token_hs(model, processor, None, prompt)
                h_wk = last_token_hs(model, processor, orig, prompt)
                h_cf = last_token_hs(model, processor, cfimg, prompt)
                torch.save(
                    {
                        "split": split,
                        "role": role,
                        "row_idx": ex["row_idx"],
                        "prompt": prompt,
                        "h_no": h_no.half(),
                        "h_wk": h_wk.half(),
                        "h_cf": h_cf.half(),
                    },
                    dest,
                )
                print(f"  saved {dest.name}", flush=True)

    if args.extract_only:
        print("extract_only done", flush=True)
        return

    # ---- fit M + geometry ----
    geometry = {}
    maps: Dict[Tuple[str, int, str, int], dict] = {}
    summary_rows = []
    all_results = []

    for split in args.splits:
        train_ids = {e["row_idx"] for e in all_ex[split]["train"]}
        test_ids = {e["row_idx"] for e in all_ex[split]["test"]}
        train_hs, test_hs = [], []
        for path in sorted(hs_dir.glob(f"{split}__*.pt")):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            if obj["row_idx"] in train_ids:
                train_hs.append(obj)
            elif obj["row_idx"] in test_ids:
                test_hs.append(obj)
        print(f"{split}: loaded triples train={len(train_hs)} test={len(test_hs)}", flush=True)

        geometry[split] = {"layers": []}
        for L in args.layers:
            li = layer_index(L)
            Hno = np.stack([t["h_no"][li].float().numpy() for t in train_hs])
            Hwk = np.stack([t["h_wk"][li].float().numpy() for t in train_hs])
            Hcf = np.stack([t["h_cf"][li].float().numpy() for t in train_hs])
            Himg = np.concatenate([Hwk, Hcf], 0)
            Htgt = np.concatenate([Hno, Hno], 0)

            layer_geo = {"layer": L, "methods": {}}
            for rank in args.ranks:
                specs = {
                    "projector": fit_projector(Hno, rank),
                    "rrr": fit_rrr(Himg, Htgt, rank, args.ridge),
                }
                for name, spec in specs.items():
                    maps[(split, L, name, rank)] = spec
                    # diagnostics on held-out test triples
                    stats = defaultdict(list)
                    for t in test_hs:
                        hno = t["h_no"][li].float().numpy()
                        hwk = t["h_wk"][li].float().numpy()
                        hcf = t["h_cf"][li].float().numpy()
                        mwk, mcf, mno = apply_M(spec, hwk), apply_M(spec, hcf), apply_M(spec, hno)
                        vwk, vcf = hwk - mwk, hcf - mcf
                        stats["cos_Mwk_hno"].append(cos(mwk, hno))
                        stats["cos_Mcf_hno"].append(cos(mcf, hno))
                        stats["cos_Mwk_Mcf"].append(cos(mwk, mcf))
                        stats["cos_vis_wk_cf"].append(cos(vwk, vcf))
                        stats["cos_raw_wk_cf"].append(cos(hwk, hcf))
                        stats["cos_raw_wk_hno"].append(cos(hwk, hno))
                        stats["rel_vis_wk"].append(float(np.linalg.norm(vwk) / (np.linalg.norm(hwk) + 1e-12)))
                    agg = {k: float(np.mean(v)) for k, v in stats.items()}
                    layer_geo["methods"][f"{name}|r{rank}"] = agg
                    print(
                        f"  {split} L{L} {name:9s} r{rank:2d}  "
                        f"M~h_no={agg['cos_Mwk_hno']:.3f}/{agg['cos_Mcf_hno']:.3f}  "
                        f"Mwk~Mcf={agg['cos_Mwk_Mcf']:.3f}  "
                        f"visWK~visCF={agg['cos_vis_wk_cf']:.3f}  "
                        f"(raw WK~CF={agg['cos_raw_wk_cf']:.3f} WK~no={agg['cos_raw_wk_hno']:.3f})",
                        flush=True,
                    )
            geometry[split]["layers"].append(layer_geo)

    (args.out_dir / "geometry.json").write_text(json.dumps(geometry, indent=2))

    # ---- steer on test (subset of ranks/layers to keep runtime sane) ----
    steer_layers = [L for L in args.layers if L in (18, 20, 24)]
    steer_ranks = [r for r in args.ranks if r in (8, 16)] or args.ranks[:1]
    methods = ["baseline", "projector", "rrr"]

    for split in args.splits:
        test_ex = all_ex[split]["test"]
        for method in methods:
            configs = []
            if method == "baseline":
                configs.append({"name": "baseline", "method": "baseline"})
            else:
                for Lset in ([steer_layers], [steer_layers[len(steer_layers) // 2]]):
                    for rank in steer_ranks:
                        for g in args.gammas:
                            configs.append(
                                {
                                    "name": f"{method}|L{'-'.join(map(str,Lset))}|r{rank}|g{g:g}",
                                    "method": method,
                                    "layers": list(Lset),
                                    "rank": rank,
                                    "gamma": g,
                                }
                            )
            seen = set()
            configs = [c for c in configs if not (c["name"] in seen or seen.add(c["name"]))]

            for cfg in configs:
                print(f"\n=== {split} :: {cfg['name']} ===", flush=True)
                metrics = defaultdict(list)
                for ex in test_ex:
                    prompt = make_prompt(
                        split, ex["object"], ex["wk_answer"], ex["cf_answer"], ex["row_idx"], args.seed
                    )
                    orig, cfimg = resize_pair(
                        decode_image(ex["original_image"]),
                        decode_image(ex["counterfact_image"]),
                        args.max_side,
                    )
                    for sigma in args.sigmas:
                        img_wk, img_cf = add_shared_noise(
                            orig, cfimg, sigma, stable_seed(args.seed, split, ex["row_idx"], sigma, "gauss")
                        )
                        hooks = {}
                        if cfg["method"] != "baseline":
                            for L in cfg["layers"]:
                                spec = maps[(split, L, cfg["method"], cfg["rank"])]
                                hooks[L] = PriorMapHook(spec, cfg["gamma"])
                        attached = []
                        try:
                            for L, hook in hooks.items():
                                hook.attach(layer_modules[L - 1])
                                attached.append(hook)
                            sc_wk = score_answers(
                                model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                            sc_cf = score_answers(
                                model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                        finally:
                            for hook in attached:
                                hook.detach()
                        B = 0.5 * (sc_cf["margin"] + sc_wk["margin"])
                        V = 0.5 * (sc_cf["margin"] - sc_wk["margin"])
                        rec = {
                            "split": split,
                            "config": cfg["name"],
                            "method": cfg["method"],
                            "row_idx": ex["row_idx"],
                            "sigma": sigma,
                            "margin_wk_image": sc_wk["margin"],
                            "margin_cf_image": sc_cf["margin"],
                            "prior_B": B,
                            "visual_V": V,
                            "original_correct": sc_wk["margin"] < 0,
                            "counterfact_correct": sc_cf["margin"] > 0,
                        }
                        all_results.append(rec)
                        metrics[sigma].append(rec)
                for sigma in args.sigmas:
                    rs = metrics[sigma]
                    row = {
                        "split": split,
                        "method": cfg["method"],
                        "config": cfg["name"],
                        "sigma": sigma,
                        "n": len(rs),
                        "acc_original": float(np.mean([r["original_correct"] for r in rs])),
                        "acc_counterfact": float(np.mean([r["counterfact_correct"] for r in rs])),
                        "V_mean": float(np.mean([r["visual_V"] for r in rs])),
                        "B_mean": float(np.mean([r["prior_B"] for r in rs])),
                    }
                    summary_rows.append(row)
                    print(
                        f"  σ={sigma:3d} accWK={row['acc_original']:.3f} accCF={row['acc_counterfact']:.3f} "
                        f"V={row['V_mean']:+.3f} B={row['B_mean']:+.3f}",
                        flush=True,
                    )

    with (args.out_dir / "pair_results.jsonl").open("w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2))

    # judge: noisy CF gain, original preserved, and color vis residuals not forced antipodal
    judgment = []
    by_key = defaultdict(dict)
    for r in summary_rows:
        by_key[(r["split"], r["sigma"], r["config"])] = r
    for split in args.splits:
        base = {s: by_key[(split, s, "baseline")] for s in args.sigmas if (split, s, "baseline") in by_key}
        names = sorted({r["config"] for r in summary_rows if r["split"] == split and r["method"] != "baseline"})
        best, best_score = None, -1e9
        for name in names:
            noisy = [s for s in args.sigmas if s >= 160]
            score = float(np.mean([by_key[(split, s, name)]["acc_counterfact"] for s in noisy]))
            drop = float(
                np.mean([base[s]["acc_original"] - by_key[(split, s, name)]["acc_original"] for s in args.sigmas])
            )
            score = score - max(0.0, drop - 0.02) * 2
            if score > best_score:
                best_score, best = score, name
        if best is None:
            judgment.append({"split": split, "status": "no_configs"})
            continue
        gains = []
        for s in args.sigmas:
            b, t = base[s], by_key[(split, s, best)]
            gains.append(
                {
                    "sigma": s,
                    "d_acc_cf": t["acc_counterfact"] - b["acc_counterfact"],
                    "d_acc_wk": t["acc_original"] - b["acc_original"],
                    "d_V": t["V_mean"] - b["V_mean"],
                }
            )
        noisy = [g for g in gains if g["sigma"] >= 160]
        ok = (
            np.mean([g["d_acc_cf"] for g in noisy]) >= 0.05
            and np.mean([g["d_acc_wk"] for g in gains]) >= -0.02
            and np.mean([g["d_V"] for g in noisy]) > 0
        )
        # geometry check: color visual residuals should not be strongly negative
        vis_cos = []
        for layer_row in geometry[split]["layers"]:
            for mk, agg in layer_row["methods"].items():
                vis_cos.append(agg["cos_vis_wk_cf"])
        judgment.append(
            {
                "split": split,
                "best_config": best,
                "gains": gains,
                "hypothesis_supported": bool(ok),
                "mean_test_vis_wk_cf_cos": float(np.mean(vis_cos)) if vis_cos else None,
                "note": "color: expect vis cos near 0 (not -1); size: more negative OK",
            }
        )
        print(f"JUDGE {split}: best={best} supported={ok}", flush=True)

    (args.out_dir / "judgment.json").write_text(json.dumps(judgment, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
