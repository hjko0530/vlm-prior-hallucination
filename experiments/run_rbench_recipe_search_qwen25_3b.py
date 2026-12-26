#!/usr/bin/env python3
"""R-Bench recipe search on Qwen2.5-VL-3B.

Protocol (same as MMBench noisy_m_noisyσ / corrupt_m_patch):
  1. Decode / HS always on R-Bench *distorted* image (dis_image)
  2. v = h(dis) − h(dis + perturb)
       perturb = white Gaussian N(0,σ)  OR  spectral GBN  OR  random square patches
  3. Steered decode on dis with MeanAddHook(v, γ) at layer L

Sample: 20% stratified by task type, seed=42.
Supports --tasks (e.g. MCQ VQA) and --shard/--num_shards for multi-GPU splits.
Search grid: layers × gammas × sigmas (noise) or layers × gammas (patch).
--noise_type {white,gbn,patch} selects the extra field used to build v.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import MeanAddHook, get_layers, stable_seed  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402

DEFAULT_DATA = HERE.parent / "benchmarks" / "R-Bench" / "All.parquet"
DEFAULT_MODEL = HERE.parent / "Qwen2.5-VL-3B-Instruct"
DEFAULT_OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_3b_rbench_recipe_search_20pct_mcq_vqa")
)


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def bytes_to_pil(obj) -> Image.Image:
    b = obj["bytes"] if isinstance(obj, dict) else obj
    return Image.open(io.BytesIO(b)).convert("RGB")


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def gaussian_blue_noise_field(
    h: int, w: int, channels: int, sigma: float, seed: int, beta: float = 1.0
) -> np.ndarray:
    """Spectral GBN with spatial std=sigma: FFT(white)×|f|^β (DC=0) → IFFT → rescale."""
    rng = np.random.default_rng(int(seed))
    out = np.empty((h, w, channels), dtype=np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    freq = np.sqrt(fx * fx + fy * fy).astype(np.float32)
    weight = np.power(freq, float(beta), dtype=np.float32)
    weight[0, 0] = 0.0
    for c in range(channels):
        white = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        F = np.fft.rfft2(white) * weight
        blue = np.fft.irfft2(F, s=(h, w)).astype(np.float32)
        std = float(blue.std())
        if std < 1e-8:
            blue = rng.normal(0.0, float(sigma), size=(h, w)).astype(np.float32)
        else:
            blue *= float(sigma) / std
        out[:, :, c] = blue
    return out


def add_image_gbn(
    img: Image.Image, sigma: float, seed: int, beta: float = 1.0
) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, c = x.shape
    noise = gaussian_blue_noise_field(h, w, c, sigma, seed, beta=beta)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def add_extra_noise(
    img: Image.Image,
    sigma: float,
    seed: int,
    noise_type: str,
    gbn_beta: float,
) -> Image.Image:
    if noise_type == "white":
        return add_image_gaussian_noise(img, sigma, seed)
    if noise_type == "gbn":
        return add_image_gbn(img, sigma, seed, beta=gbn_beta)
    raise ValueError(f"unknown noise_type={noise_type}")


def add_random_patches(
    img: Image.Image,
    patch_size: int,
    area_frac: float,
    seed: int,
    fill: str = "black",
) -> Image.Image:
    """Same placement as MMBench corrupt_m_patch: n=ceil(area*H*W/ps^2) random squares."""
    im = img.convert("RGB")
    x = np.asarray(im, dtype=np.uint8).copy()
    h, w = x.shape[:2]
    ps = int(max(1, min(patch_size, h, w)))
    area_frac = float(np.clip(area_frac, 0.0, 1.0))
    n_patches = int(np.ceil(area_frac * h * w / max(ps * ps, 1)))
    n_patches = max(1, n_patches) if area_frac > 0 else 0
    rng = np.random.default_rng(int(seed))
    if fill == "mean":
        color = tuple(int(v) for v in x.reshape(-1, 3).mean(axis=0))
    elif fill == "gray":
        color = (128, 128, 128)
    else:
        color = (0, 0, 0)
    for _ in range(n_patches):
        y0 = int(rng.integers(0, max(1, h - ps + 1)))
        x0 = int(rng.integers(0, max(1, w - ps + 1)))
        if fill == "noise":
            x[y0 : y0 + ps, x0 : x0 + ps] = rng.integers(0, 256, size=(ps, ps, 3), dtype=np.uint8)
        elif fill == "random":
            x[y0 : y0 + ps, x0 : x0 + ps] = tuple(int(c) for c in rng.integers(0, 256, size=3))
        else:
            x[y0 : y0 + ps, x0 : x0 + ps] = color
    return Image.fromarray(x, "RGB")


def fmt_area_frac(af: float) -> str:
    s = f"{float(af):.2f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def build_prompt(task: str, question: str, choice: str) -> str:
    if task == "MCQ":
        return (
            f"{question}\n{choice}\n"
            "Answer with the option's letter from the given choices directly."
        )
    if task == "VQA":
        return f"{question}. Please answer no more than 10 words"
    if task == "CAP":
        return (
            "Please describe this image in general. Directly provide the description, "
            "do not include prefix like 'This image depicts'"
        )
    raise ValueError(task)


def norm_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def token_f1(pred: str, ref: str) -> float:
    p, r = set(norm_text(pred).split()), set(norm_text(ref).split())
    if not p or not r:
        return 0.0
    inter = len(p & r)
    if not inter:
        return 0.0
    prec, rec = inter / len(p), inter / len(r)
    return 2 * prec * rec / (prec + rec)


def parse_cap_refs(answer: str):
    try:
        refs = ast.literal_eval(answer)
        if isinstance(refs, list):
            return [str(x) for x in refs]
    except Exception:
        pass
    return [str(answer)]


def score_ok(task: str, response: str, answer: str) -> tuple[bool, str]:
    if task == "MCQ":
        pred = extract_answer_letter(response) or ""
        gt = str(answer).strip().upper()[:1]
        return bool(pred) and pred.upper()[:1] == gt, pred
    if task == "VQA":
        pred = response.strip()
        gt = str(answer).strip()
        pn, gn = norm_text(pred), norm_text(gt)
        ok = bool(gn) and (gn == pn or gn in pn or pn in gn or token_f1(pred, gt) >= 0.5)
        return ok, pred
    refs = parse_cap_refs(answer)
    pred = response.strip()
    best = max((token_f1(pred, r) for r in refs), default=0.0)
    contain = any(
        norm_text(r) in norm_text(pred) or norm_text(pred) in norm_text(r)
        for r in refs
        if norm_text(r)
    )
    return (best >= 0.3 or contain), pred[:300]


def build_chat_inputs(model, processor, prompt: str, image: Image.Image):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {
        k: (
            v.to(model.device).to(torch.bfloat16)
            if torch.is_tensor(v) and v.dtype.is_floating_point
            else v.to(model.device)
            if torch.is_tensor(v)
            else v
        )
        for k, v in inputs.items()
    }


@torch.no_grad()
def prefill_hs(model, processor, image, prompt, layers: list[int]):
    inputs = build_chat_inputs(model, processor, prompt, image)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out
    return hs


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens: int) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(gen, skip_special_tokens=True).strip()


def stratified_sample(
    types: list[str],
    seed: int,
    ratio: float,
    allowed_tasks: set[str] | None = None,
) -> list[int]:
    """Pick ~ratio per task type (optionally restricted to allowed_tasks)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i, t in enumerate(types):
        if allowed_tasks is not None and t not in allowed_tasks:
            continue
        by[t].append(i)
    idxs = []
    for t in sorted(by):
        members = by[t]
        k = max(1, int(round(ratio * len(members))))
        pick = rng.choice(members, size=min(k, len(members)), replace=False).tolist()
        idxs.extend(int(x) for x in pick)
    return sorted(idxs)


def apply_shard(idxs: list[int], shard: int, num_shards: int) -> list[int]:
    if num_shards <= 1:
        return idxs
    if shard < 0 or shard >= num_shards:
        raise SystemExit(f"shard must be in [0, {num_shards})")
    # deterministic round-robin on sorted ids
    return [i for k, i in enumerate(idxs) if k % num_shards == shard]


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["i"], r["config"]))
    return done


def summarize(jsonl: Path, out_dir: Path, configs: list[dict]):
    rows = [json.loads(l) for l in jsonl.open() if l.strip()]
    by_cfg = defaultdict(list)
    by_cfg_task = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_cfg[r["config"]].append(bool(r["correct"]))
        by_cfg_task[r["config"]][r["type"]].append(bool(r["correct"]))

    base = by_cfg.get("baseline")
    base_acc = sum(base) / len(base) if base else None
    ranked = []
    for cfg in configs:
        name = cfg["name"]
        xs = by_cfg.get(name)
        if not xs:
            continue
        acc = sum(xs) / len(xs)
        item = {
            "config": name,
            "recipe": cfg.get("recipe"),
            "layer": cfg.get("layer"),
            "gamma": cfg.get("gamma"),
            "sigma": cfg.get("sigma"),
            "patch_size": cfg.get("patch_size"),
            "area_frac": cfg.get("area_frac"),
            "n": len(xs),
            "acc": acc,
            "delta": (acc - base_acc) if base_acc is not None else None,
            "by_task": {
                t: sum(v) / len(v) for t, v in by_cfg_task[name].items()
            },
        }
        ranked.append(item)
    ranked.sort(key=lambda x: (x["delta"] if x["delta"] is not None else -1e9, x["acc"]), reverse=True)
    summary = {
        "baseline_acc": base_acc,
        "n_baseline": len(base) if base else 0,
        "ranked": ranked,
        "top3": [r for r in ranked if r["config"] != "baseline"][:3],
    }
    dump(out_dir / "summary.json", summary)
    dump(out_dir / "ranked.json", ranked)
    dump(out_dir / "top3.json", summary["top3"])
    return summary


def build_configs(
    layers,
    gammas,
    sigmas,
    noise_type: str = "white",
    hs_mean_k: int = 1,
    patch_size: int | None = None,
    area_frac: float | None = None,
):
    if hs_mean_k < 1:
        raise ValueError(f"hs_mean_k must be >=1, got {hs_mean_k}")
    configs = [
        {
            "name": "baseline",
            "recipe": "baseline",
            "layer": None,
            "gamma": None,
            "sigma": None,
            "patch_size": None,
            "area_frac": None,
        }
    ]
    if noise_type == "patch":
        if patch_size is None or area_frac is None:
            raise ValueError("patch noise requires patch_size and area_frac")
        recipe = "dis_m_patch" if hs_mean_k == 1 else f"dis_m_meanK{hs_mean_k}patch"
        af = fmt_area_frac(area_frac)
        for L in layers:
            for g in gammas:
                configs.append(
                    {
                        "name": f"{recipe}|L{L}|g{g}|ps{int(patch_size)}|a{af}",
                        "recipe": recipe,
                        "layer": int(L),
                        "gamma": float(g),
                        "sigma": None,
                        "patch_size": int(patch_size),
                        "area_frac": float(area_frac),
                    }
                )
        return configs
    if noise_type == "white":
        recipe = "dis_m_disσ" if hs_mean_k == 1 else f"dis_m_meanK{hs_mean_k}σ"
    elif noise_type == "gbn":
        recipe = "dis_m_disσgbn" if hs_mean_k == 1 else f"dis_m_meanK{hs_mean_k}σgbn"
    else:
        raise ValueError(f"unknown noise_type={noise_type}")
    for L in layers:
        for g in gammas:
            for s in sigmas:
                configs.append(
                    {
                        "name": f"{recipe}|L{L}|g{g}|σ{int(s)}",
                        "recipe": recipe,
                        "layer": int(L),
                        "gamma": float(g),
                        "sigma": float(s),
                        "patch_size": None,
                        "area_frac": None,
                    }
                )
    return configs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--sample_ratio", type=float, default=0.2)
    p.add_argument("--tasks", nargs="+", default=["MCQ", "VQA", "CAP"], help="Task types to include")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--layers", nargs="+", type=int, default=[28, 30, 32, 34])
    p.add_argument("--gammas", nargs="+", type=float, default=[1.0, 1.5, 2.0])
    p.add_argument("--sigmas", nargs="+", type=float, default=[80, 160, 240, 320, 400])
    p.add_argument(
        "--only_configs",
        nargs="+",
        default=None,
        help=(
            "If set, keep baseline + these steered config names only "
            "(e.g. 'dis_m_disσ|L28|g1.0|σ80' or '...σgbn|...'). Names must match build_configs()."
        ),
    )
    p.add_argument(
        "--noise_type",
        choices=["white", "gbn", "patch"],
        default="white",
        help="Perturb for v=h(dis)-h(dis+perturb): white Gaussian, spectral GBN, or random patches",
    )
    p.add_argument("--gbn_beta", type=float, default=1.0, help="GBN spectral |f|^beta (DC=0)")
    p.add_argument("--patch_size", type=int, default=25, help="Square patch side in pixels (noise_type=patch)")
    p.add_argument("--area_frac", type=float, default=0.15, help="Target covered area fraction (noise_type=patch)")
    p.add_argument(
        "--patch_fill",
        choices=["black", "gray", "mean", "noise", "random"],
        default="black",
        help="Patch fill (same options as MMBench corrupt_m_patch)",
    )
    p.add_argument(
        "--hs_mean_k",
        type=int,
        default=1,
        help=(
            "If >1, average HS over K independent noise seeds: "
            "v=h(dis)-mean_k h(dis+noise_k). Reduces seed-specific noise in the vector."
        ),
    )
    p.add_argument("--max_new_tokens_mcq", type=int, default=16)
    p.add_argument("--max_new_tokens_vqa", type=int, default=32)
    p.add_argument("--max_new_tokens_cap", type=int, default=96)
    p.add_argument("--analyze_only", action="store_true")
    p.add_argument(
        "--merge_jsonls",
        nargs="*",
        default=None,
        help="With --analyze_only: merge these jsonl paths (default: out_dir/pair_results*.jsonl)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    try:
        import torch.cuda.memory as _m

        _m.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = set(args.tasks)
    jsonl = out_dir / "pair_results.jsonl"
    if args.num_shards > 1:
        jsonl = out_dir / f"pair_results.shard{args.shard}.jsonl"

    configs = build_configs(
        args.layers,
        args.gammas,
        args.sigmas,
        noise_type=args.noise_type,
        hs_mean_k=args.hs_mean_k,
        patch_size=args.patch_size,
        area_frac=args.area_frac,
    )
    if args.only_configs:
        want = set(args.only_configs) | {"baseline"}
        configs = [c for c in configs if c["name"] in want]
        missing = want - {c["name"] for c in configs}
        if missing:
            raise SystemExit(f"--only_configs not found in grid: {sorted(missing)}")
        # Prefill only layers that appear in kept steered configs.
        args.layers = sorted({int(c["layer"]) for c in configs if c["layer"] is not None})

    if args.analyze_only:
        if args.merge_jsonls is not None or args.num_shards > 1 or list(out_dir.glob("pair_results*.jsonl")):
            paths = args.merge_jsonls
            if not paths:
                paths = sorted(str(p) for p in out_dir.glob("pair_results*.jsonl"))
            merged = out_dir / "pair_results.merged.jsonl"
            with merged.open("w") as fout:
                for p in paths:
                    with open(p) as fin:
                        for line in fin:
                            if line.strip():
                                fout.write(line if line.endswith("\n") else line + "\n")
            jsonl = merged
        s = summarize(jsonl, out_dir, configs)
        print("baseline", s["baseline_acc"])
        print("top3", json.dumps(s["top3"], indent=2))
        return

    print(f"Loading {args.data}", flush=True)
    table = pq.read_table(str(args.data))
    types = [table.column("type")[i].as_py() for i in range(table.num_rows)]
    all_idxs = stratified_sample(
        types, args.sample_seed, args.sample_ratio, allowed_tasks=allowed
    )
    idxs = apply_shard(all_idxs, args.shard, args.num_shards)

    type_counts = Counter(types[i] for i in idxs)
    print(
        f"tasks={sorted(allowed)} shard={args.shard}/{args.num_shards} "
        f"n={len(idxs)}/{len(all_idxs)} type_counts={dict(type_counts)} n_configs={len(configs)}",
        flush=True,
    )
    dump(
        out_dir / f"sample_ids.shard{args.shard}.json",
        [{"i": i, "type": types[i], "name": table.column("name")[i].as_py()} for i in idxs],
    )
    dump(
        out_dir / f"run_config.shard{args.shard}.json",
        {
            "protocol": (
                "v=h(dis)-h(dis+patch); decode on dis; MeanAddHook(γ) at L; "
                f"noise_type=patch; ps={args.patch_size}; a={args.area_frac}; "
                f"fill={args.patch_fill}; hs_mean_k={args.hs_mean_k}"
                if args.noise_type == "patch"
                else (
                    "v=h(dis)-mean_k h(dis+noise_σ); decode on dis; MeanAddHook(γ) at L; "
                    f"noise_type={args.noise_type}; hs_mean_k={args.hs_mean_k}"
                )
            ),
            "model": str(args.model_path),
            "data": str(args.data),
            "sample_ratio": args.sample_ratio,
            "sample_seed": args.sample_seed,
            "tasks": sorted(allowed),
            "shard": args.shard,
            "num_shards": args.num_shards,
            "n_all": len(all_idxs),
            "n": len(idxs),
            "type_counts": dict(type_counts),
            "layers": args.layers,
            "gammas": args.gammas,
            "sigmas": args.sigmas if args.noise_type != "patch" else None,
            "noise_type": args.noise_type,
            "gbn_beta": args.gbn_beta if args.noise_type == "gbn" else None,
            "patch_size": args.patch_size if args.noise_type == "patch" else None,
            "area_frac": args.area_frac if args.noise_type == "patch" else None,
            "patch_fill": args.patch_fill if args.noise_type == "patch" else None,
            "hs_mean_k": args.hs_mean_k,
            "only_configs": args.only_configs,
            "config_names": [c["name"] for c in configs],
            "n_configs": len(configs),
        },
    )

    done = load_done(jsonl)
    print(f"resume done={len(done)} / {len(idxs) * len(configs)}", flush=True)

    print("Loading model...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    print(f"n_decoder_layers={n_layers}", flush=True)
    for L in args.layers:
        if L < 1 or L > n_layers:
            raise SystemExit(f"layer {L} out of range 1..{n_layers}")

    tok_budget = {"MCQ": args.max_new_tokens_mcq, "VQA": args.max_new_tokens_vqa, "CAP": args.max_new_tokens_cap}
    t0 = time.time()
    ran = 0

    with jsonl.open("a") as fout:
        for j, i in enumerate(idxs):
            row = {c: table.column(c)[i].as_py() for c in table.column_names}
            task = row["type"]
            prompt = build_prompt(task, row["question"], row["choice"])
            dis = bytes_to_pil(row["dis_image"])
            max_tok = tok_budget[task]

            # skip if all configs done for this sample
            pending = [c for c in configs if (i, c["name"]) not in done]
            if not pending:
                continue

            need_hs = any(c["name"] != "baseline" for c in pending)
            hs_dis = prefill_hs(model, processor, dis, prompt, args.layers) if need_hs else None

            hs_by_sigma = {}
            hs_patch = None
            if need_hs and args.noise_type == "patch":
                seed_tag = "rbench_patch" if args.hs_mean_k == 1 else "rbench_patch_meanK"
                acc = None
                for k in range(args.hs_mean_k):
                    patched = add_random_patches(
                        dis,
                        args.patch_size,
                        args.area_frac,
                        stable_seed(
                            args.sample_seed,
                            seed_tag,
                            i,
                            int(args.patch_size),
                            int(round(args.area_frac * 1000)),
                            k,
                        ),
                        fill=args.patch_fill,
                    )
                    hs_k = prefill_hs(model, processor, patched, prompt, args.layers)
                    if acc is None:
                        acc = {L: hs_k[L].clone() for L in hs_k}
                    else:
                        for L in acc:
                            acc[L] += hs_k[L]
                hs_patch = {L: (acc[L] / float(args.hs_mean_k)) for L in acc}
            elif need_hs:
                seed_tag = "rbench_extraσ" if args.noise_type == "white" else "rbench_extraσ_gbn"
                if args.hs_mean_k > 1:
                    seed_tag = f"{seed_tag}_meanK"
                for s in sorted({c["sigma"] for c in pending if c["sigma"] is not None}):
                    acc = None
                    for k in range(args.hs_mean_k):
                        noisy = add_extra_noise(
                            dis,
                            s,
                            stable_seed(args.sample_seed, seed_tag, i, int(s), k),
                            args.noise_type,
                            args.gbn_beta,
                        )
                        hs_k = prefill_hs(model, processor, noisy, prompt, args.layers)
                        if acc is None:
                            acc = {L: hs_k[L].clone() for L in hs_k}
                        else:
                            for L in acc:
                                acc[L] += hs_k[L]
                    hs_by_sigma[s] = {L: (acc[L] / float(args.hs_mean_k)) for L in acc}

            for cfg in pending:
                name = cfg["name"]
                try:
                    if name == "baseline":
                        text = free_decode(model, processor, dis, prompt, max_tok)
                    else:
                        if args.noise_type == "patch":
                            v = hs_dis[cfg["layer"]] - hs_patch[cfg["layer"]]
                        else:
                            v = hs_dis[cfg["layer"]] - hs_by_sigma[cfg["sigma"]][cfg["layer"]]
                        hk = MeanAddHook(v, cfg["gamma"])
                        hk.attach(layer_modules[cfg["layer"] - 1])
                        try:
                            text = free_decode(model, processor, dis, prompt, max_tok)
                        finally:
                            hk.detach()
                except Exception as e:
                    print(f"ERR i={i} {name}: {e}", flush=True)
                    text = ""
                ok, pred = score_ok(task, text, row["answer"])
                rec = {
                    "i": i,
                    "sample_j": j,
                    "name": row["name"],
                    "type": task,
                    "distortion": int(row["distortion"]),
                    "strength": int(row["strength"]),
                    "config": name,
                    "recipe": cfg["recipe"],
                    "layer": cfg["layer"],
                    "gamma": cfg["gamma"],
                    "sigma": cfg["sigma"],
                    "patch_size": cfg.get("patch_size") if name != "baseline" else None,
                    "area_frac": cfg.get("area_frac") if name != "baseline" else None,
                    "hs_mean_k": args.hs_mean_k if name != "baseline" else None,
                    "noise_type": args.noise_type if name != "baseline" else None,
                    "answer": row["answer"],
                    "response": text,
                    "pred": pred,
                    "correct": ok,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((i, name))
                ran += 1

            if (j + 1) % 5 == 0 or j == 0:
                rate = ran / max(time.time() - t0, 1e-6)
                left = len(idxs) * len(configs) - len(done)
                eta = left / rate / 3600 if rate > 0 else float("inf")
                print(
                    f"  sample {j+1}/{len(idxs)} ran={ran} done={len(done)} "
                    f"{rate:.2f} cfg/s ETA={eta:.2f}h",
                    flush=True,
                )
            if (j + 1) % 20 == 0:
                try:
                    # avoid clobbering peer-shard summary.json
                    if args.num_shards > 1:
                        dump(
                            out_dir / f"summary.partial.shard{args.shard}.json",
                            {"done": len(done), "ran": ran},
                        )
                    else:
                        summarize(jsonl, out_dir, configs)
                except Exception as e:
                    print("summarize warn", e, flush=True)

    summary = summarize(jsonl, out_dir, configs)
    if args.num_shards > 1:
        dump(out_dir / f"summary.shard{args.shard}.json", summary)
        dump(out_dir / f"top3.shard{args.shard}.json", summary["top3"])
    print("DONE", out_dir, f"shard={args.shard}", flush=True)
    print("baseline", summary["baseline_acc"], flush=True)
    print("TOP3:", flush=True)
    for r in summary["top3"]:
        print(
            f"  {r['config']} acc={r['acc']:.4f} Δ={r['delta']:+.4f} by_task={r['by_task']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
