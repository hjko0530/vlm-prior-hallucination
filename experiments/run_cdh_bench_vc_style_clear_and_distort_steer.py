#!/usr/bin/env python3
"""CDH vc-style no-CoT: clear ± steer, then RobustBench distortions ± steer.

Prompt (same as run_cdh_bench_prompt_vc_style_noco_t):
  Look at the image carefully. ... Put final answer in <ans></ans>. No CoT.

Configs
  1) clear:
       baseline_clear
       clear_v|L{L}|g{γ}|σ{σ_pure}   v = h(clear) − h(pureGauss)
  2) each RobustBench (aug, severity):
       baseline|{aug}|sev{S}
       distort_v|{aug}|sev{S}|L{L}|g{γ}|σ{σ_pure}
         v = h(distorted) − h(pureGauss), decode on distorted

Default (--official_vrb): same grid as VRB MMBench whole run
  - all SEVERITY_PARAMS augs × severities {1,3,5}
  - all BINARY_AUGMENTATIONS at sev 0
  L=27, γ=2, σ_pure=480, n=50.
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
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    get_layers,
    load_model,
    stable_seed,
)
from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    prefill_last_hs,
    pure_gauss_image,
    resize_max,
)
from run_cdh_bench_clear_minus_gauss_cot_ans import (  # noqa: E402
    extract_ans_block,
    parse_tagged,
)
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt  # noqa: E402
import aug as vr_aug  # noqa: E402
from infer_utils import make_augmenter  # noqa: E402
from PIL import ImageFilter  # noqa: E402

# Match run_vlm_robustbench_official_baseline_mmbench.OFFICIAL_SEVS
OFFICIAL_SEVS = [1, 3, 5]

# Visual-Counterfact family grids (user-specified CDH pilot)
VC_BLUR_RADII = [0, 8, 16, 24, 32]
VC_NOISE_SIGMAS = [0, 160, 240, 320]
VC_PAD_NS = [1, 2, 4, 6, 8]
VC_PAD_BG_SIGMA = 480.0

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_vc_style_clear_distort_steer_n50_vrb_official"

LAYER = 27
GAMMA = 2.0
SIGMA_PURE = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 32


def official_vrb_work() -> list[tuple[str, int]]:
    """Same corrupt settings as VRB MMBench whole baseline (excl. clear)."""
    work: list[tuple[str, int]] = []
    for aug in sorted(vr_aug.SEVERITY_PARAMS.keys()):
        for sev in OFFICIAL_SEVS:
            work.append((aug, sev))
    for aug in sorted(vr_aug.BINARY_AUGMENTATIONS):
        work.append((aug, 0))
    return work


def vc_family_work() -> list[tuple[str, float, str]]:
    """Return (kind, level, tag) for VC-style blur / pixel-Gauss / shrink+pad."""
    work: list[tuple[str, float, str]] = []
    for r in VC_BLUR_RADII:
        work.append(("blur", float(r), f"r{int(r)}"))
    for s in VC_NOISE_SIGMAS:
        work.append(("noise", float(s), f"σ{int(s)}"))
    for n in VC_PAD_NS:
        work.append(("pad", float(n), f"n{int(n)}"))
    return work


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def apply_blur(img: Image.Image, radius: float) -> Image.Image:
    if radius <= 0:
        return img.copy()
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=float(radius)))


def resize_pad_center(img: Image.Image, n: int, seed: int) -> Image.Image:
    """Shrink to 1/n and paste centered on mid-gray + N(0, 480) canvas (VC pad)."""
    W, H = img.size
    tw, th = max(1, int(W / max(n, 1))), max(1, int(H / max(n, 1)))
    small = img.resize((tw, th), Image.Resampling.LANCZOS)
    bg = pure_gauss_image((W, H), VC_PAD_BG_SIGMA, seed)
    out = bg.copy()
    out.paste(small, ((W - tw) // 2, (H - th) // 2))
    return out


def apply_vc_family(
    img: Image.Image, kind: str, level: float, seed: int
) -> Image.Image:
    if kind == "blur":
        return apply_blur(img, level)
    if kind == "noise":
        return add_pixel_gauss(img, level, seed)
    if kind == "pad":
        return resize_pad_center(img, int(level), seed)
    raise ValueError(f"unknown vc family kind: {kind}")


def score_vc(text: str, gt: str, task: str) -> tuple[str | None, bool, bool]:
    """Return (pred, correct, has_ans_tag). Prefer <ans> block, else whole text."""
    inner, has_tag = extract_ans_block(text)
    pred = parse_tagged(inner, task) if has_tag else None
    if not pred:
        pred = parse_tagged(text, task)
    ok = bool(pred) and pred == gt
    return pred, ok, has_tag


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
    by_pair: dict = {}
    for r in subset:
        by_pair.setdefault(r["pair_id"], {})[r["side"]] = r
    cs = [r for r in subset if r["side"] == "commonsense"]
    cf = [r for r in subset if r["side"] == "counterfactual"]

    def acc(xs):
        return float(np.mean([r["correct"] for r in xs])) if xs else float("nan")

    both = 0
    n_pairs = 0
    for d in by_pair.values():
        if "commonsense" in d and "counterfactual" in d:
            n_pairs += 1
            if d["commonsense"]["correct"] and d["counterfactual"]["correct"]:
                both += 1
    tag_rate = float(np.mean([bool(r.get("has_ans_tag")) for r in subset]))
    return {
        "n": len(subset),
        "n_cs": len(cs),
        "n_cf": len(cf),
        "n_pairs": n_pairs,
        "cs_acc": round(acc(cs), 4),
        "cf_acc": round(acc(cf), 4),
        "gap_cs_minus_cf": round(acc(cs) - acc(cf), 4),
        "ccr": round(both / n_pairs if n_pairs else float("nan"), 4),
        "overall_acc": round(float(np.mean([r["correct"] for r in subset])), 4),
        "tag_rate": round(tag_rate, 4),
    }


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    out: dict = {
        "by_config_task": {},
        "by_aug": {},
        "n_rows": len(rows),
    }
    configs = sorted({r["config"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    for cfg in configs:
        for task in tasks:
            sub = [r for r in rows if r["config"] == cfg and r["task"] == task]
            out["by_config_task"][f"{cfg}|{task}"] = metrics(sub)
    augs = sorted({r.get("aug", "clear") for r in rows})
    for aug in augs:
        out["by_aug"][aug] = {}
        for cfg in configs:
            for task in tasks:
                sub = [
                    r
                    for r in rows
                    if r.get("aug", "clear") == aug
                    and r["config"] == cfg
                    and r["task"] == task
                ]
                m = metrics(sub)
                if m:
                    out["by_aug"][aug][f"{cfg}|{task}"] = m
    return out


def apply_aug(
    img: Image.Image, aug_name: str, severity: int, seed: int
) -> Image.Image:
    if aug_name in ("none", "clear"):
        return img.copy()
    if aug_name in vr_aug.BINARY_AUGMENTATIONS or severity <= 0:
        params: dict = {}
    else:
        params = vr_aug.get_aug_params(aug_name, severity)
    augmenter = make_augmenter(aug_name, params, base_seed=seed)
    out = augmenter([img], sample_idx=0)[0]
    return out.convert("RGB") if out.mode != "RGB" else out


def print_table(summary: dict, configs: list[str], tasks: list[str]) -> None:
    print("\n=== CS / CF accuracy ===", flush=True)
    hdr = f"{'config':55s} {'task':4s}  CS     CF     gap    CCR    tag"
    print(hdr, flush=True)
    for cfg in configs:
        for task in tasks:
            m = summary["by_config_task"].get(f"{cfg}|{task}")
            if not m:
                continue
            print(
                f"{cfg:55s} {task:4s}  {m['cs_acc']:.3f}  {m['cf_acc']:.3f}  "
                f"{m['gap_cs_minus_cf']:+.3f}  {m['ccr']:.3f}  {m['tag_rate']:.2f}",
                flush=True,
            )


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--layer", type=int, default=LAYER)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument(
        "--official_vrb",
        action="store_true",
        default=False,
        help="Use full VRB MMBench grid: all sev-augs×{1,3,5} + binary@0",
    )
    p.add_argument(
        "--vc_family_distort",
        action="store_true",
        default=False,
        help=(
            "VC-style grids: blur r∈{0,8,16,24,32}, noise σ∈{0,160,240,320}, "
            "pad n∈{1,2,4,6,8} (shrink+Gauss pad)"
        ),
    )
    p.add_argument(
        "--no_official_vrb",
        action="store_true",
        help="Disable official grid; use --augs / --severities instead",
    )
    p.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=OFFICIAL_SEVS,
        help="Severities for non-binary augs (ignored under --official_vrb/--vc_family)",
    )
    p.add_argument(
        "--augs",
        nargs="+",
        default=None,
        help="Override severity augs (default: all SEVERITY_PARAMS)",
    )
    p.add_argument(
        "--include_binary",
        action="store_true",
        default=True,
        help="Include BINARY_AUGMENTATIONS at sev 0 (default on)",
    )
    p.add_argument("--no_binary", action="store_true")
    p.add_argument("--skip_clear", action="store_true")
    p.add_argument("--skip_distort", action="store_true")
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=50)
    args = p.parse_args()

    use_vc = bool(args.vc_family_distort)
    use_official = (args.official_vrb and not args.no_official_vrb) and not use_vc
    include_binary = args.include_binary and not args.no_binary

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ]
    if args.limit > 0:
        items = items[: args.limit]
    images_root = args.cdh_root / "data" / "images"

    clear_steer = f"clear_v|L{args.layer}|g{args.gamma:g}|σ{int(args.sigma_pure)}"
    configs: list[str] = []
    if not args.skip_clear:
        configs.extend(["baseline_clear", clear_steer])

    # (aug/kind, level, baseline_name, steer_name)
    distort_cfgs: list[tuple[str, float, str, str]] = []
    if not args.skip_distort:
        if use_vc:
            for kind, level, tag in vc_family_work():
                base = f"baseline|{kind}|{tag}"
                steer = (
                    f"distort_v|{kind}|{tag}|L{args.layer}|"
                    f"g{args.gamma:g}|σ{int(args.sigma_pure)}"
                )
                distort_cfgs.append((kind, level, base, steer))
                configs.extend([base, steer])
        else:
            if use_official:
                work = official_vrb_work()
            else:
                sev_augs = (
                    args.augs
                    if args.augs is not None
                    else sorted(vr_aug.SEVERITY_PARAMS.keys())
                )
                work = [(a, s) for a in sev_augs for s in args.severities]
                if include_binary:
                    work.extend((a, 0) for a in sorted(vr_aug.BINARY_AUGMENTATIONS))
            for aug, sev in work:
                base = f"baseline|{aug}|sev{sev}"
                steer = (
                    f"distort_v|{aug}|sev{sev}|L{args.layer}|"
                    f"g{args.gamma:g}|σ{int(args.sigma_pure)}"
                )
                distort_cfgs.append((aug, float(sev), base, steer))
                configs.extend([base, steer])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    sample = items[0]
    (args.out_dir / "prompt_design.json").write_text(
        json.dumps(
            {
                "style": "vc_style_noco_t",
                "qa_example": build_prompt(sample, "qa"),
                "mc_example": build_prompt(sample, "mc"),
                "max_new_tokens": args.max_new_tokens,
            },
            indent=2,
        )
    )
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "vc_style no-CoT; clear: v=h(clear)-h(pureGauss); "
                    "distort: v=h(distort)-h(pureGauss); MeanAdd last-token"
                    + (
                        "; VC families blur/noise/pad"
                        if use_vc
                        else "; corrupt grid matches VRB MMBench official baseline"
                        if use_official
                        else ""
                    )
                ),
                "model": str(args.model_path),
                "layer": args.layer,
                "gamma": args.gamma,
                "sigma_pure": args.sigma_pure,
                "official_vrb": use_official,
                "vc_family_distort": use_vc,
                "vc_blur_radii": VC_BLUR_RADII if use_vc else None,
                "vc_noise_sigmas": VC_NOISE_SIGMAS if use_vc else None,
                "vc_pad_ns": VC_PAD_NS if use_vc else None,
                "severities": OFFICIAL_SEVS if use_official else args.severities,
                "n_severity_augs": len(vr_aug.SEVERITY_PARAMS) if use_official else None,
                "n_binary_augs": len(vr_aug.BINARY_AUGMENTATIONS) if use_official else None,
                "n_distort_settings": len(distort_cfgs),
                "tasks": args.tasks,
                "n_pairs": len(items),
                "n_configs": len(configs),
                "prompt_style": "vc_style_noco_t",
            },
            indent=2,
        )
    )

    print(
        f"CDH vc-style clear+distort n={len(items)} L={args.layer} g={args.gamma} "
        f"σ_pure={args.sigma_pure} official_vrb={use_official} vc_family={use_vc} "
        f"distort_settings={len(distort_cfgs)} configs={len(configs)} "
        f"tasks={args.tasks}",
        flush=True,
    )
    print("QA:", build_prompt(sample, "qa"), flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    if args.layer < 1 or args.layer > len(layer_modules):
        raise RuntimeError(f"layer {args.layer} out of range")

    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0

    def run_cell(
        fout,
        *,
        pair_id,
        item,
        task,
        side,
        cfg,
        aug_name,
        decode_img,
        vec,
        severity,
    ):
        nonlocal n_run
        gt = get_gt(item, task, side)
        if cfg.startswith("baseline"):
            text = free_decode(
                model, processor, decode_img, build_prompt(item, task), args.max_new_tokens
            )
            layer = None
            gamma = 0.0
            vnorm = None
        else:
            hooks = []
            try:
                hk = MeanAddHook(vec, args.gamma)
                hk.attach(layer_modules[args.layer - 1])
                hooks.append(hk)
                text = free_decode(
                    model,
                    processor,
                    decode_img,
                    build_prompt(item, task),
                    args.max_new_tokens,
                )
            finally:
                for h in hooks:
                    h.detach()
            layer = args.layer
            gamma = args.gamma
            vnorm = float(vec.norm()) if vec is not None else None

        pred, ok, has_tag = score_vc(text, gt, task)
        rec = {
            "pair_id": pair_id,
            "pair_name": item.get("pair_name"),
            "category": item["category"],
            "subcategory": item["subcategory"],
            "side": side,
            "task": task,
            "config": cfg,
            "aug": aug_name,
            "severity": severity,
            "layer": layer,
            "gamma": gamma,
            "sigma_pure": int(args.sigma_pure),
            "gt": gt,
            "pred": pred,
            "correct": ok,
            "has_ans_tag": has_tag,
            "response": text,
            "vnorm": vnorm,
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        done.add((pair_id, side, task, cfg))
        n_run += 1
        return rec

    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                for side in ("commonsense", "counterfactual"):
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
                            args.seed, "cdh_vc", pair_id, side, task, "pure"
                        ),
                    )

                    # --- clear ---
                    if not args.skip_clear:
                        need_clear = [
                            c
                            for c in ("baseline_clear", clear_steer)
                            if (pair_id, side, task, c) not in done
                        ]
                        if need_clear:
                            vec = None
                            if clear_steer in need_clear:
                                h_c = prefill_last_hs(
                                    model, processor, clean, prompt, args.layer
                                )
                                h_p = prefill_last_hs(
                                    model, processor, pure, prompt, args.layer
                                )
                                vec = (h_c - h_p).contiguous()
                            for cfg in need_clear:
                                run_cell(
                                    fout,
                                    pair_id=pair_id,
                                    item=item,
                                    task=task,
                                    side=side,
                                    cfg=cfg,
                                    aug_name="clear",
                                    decode_img=clean,
                                    vec=vec,
                                    severity=0,
                                )
                            if vec is not None:
                                del vec

                    # --- distortions ---
                    for aug_name, sev, base_cfg, steer_cfg in distort_cfgs:
                        need = [
                            c
                            for c in (base_cfg, steer_cfg)
                            if (pair_id, side, task, c) not in done
                        ]
                        if not need:
                            continue
                        seed = stable_seed(
                            args.seed,
                            "cdh_aug",
                            aug_name,
                            sev,
                            pair_id,
                            side,
                            task,
                        )
                        if aug_name in ("blur", "noise", "pad"):
                            distorted = apply_vc_family(clean, aug_name, sev, seed)
                        else:
                            distorted = apply_aug(
                                clean,
                                aug_name,
                                int(sev),
                                seed=seed,
                            )
                        vec = None
                        if steer_cfg in need:
                            h_d = prefill_last_hs(
                                model, processor, distorted, prompt, args.layer
                            )
                            h_p = prefill_last_hs(
                                model, processor, pure, prompt, args.layer
                            )
                            vec = (h_d - h_p).contiguous()
                        for cfg in need:
                            run_cell(
                                fout,
                                pair_id=pair_id,
                                item=item,
                                task=task,
                                side=side,
                                cfg=cfg,
                                aug_name=aug_name,
                                decode_img=distorted,
                                vec=vec,
                                severity=sev,
                            )
                        if vec is not None:
                            del vec

                    torch.cuda.empty_cache()

            if (i + 1) % 5 == 0 or i == 0 or i + 1 == len(items):
                summary = summarize(jsonl)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                dt = time.time() - t0
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} "
                    f"{n_run/max(dt,1):.2f}/s t={dt:.0f}s",
                    flush=True,
                )
                # Progress: clear only (full table is huge under official VRB)
                print_table(
                    summary,
                    [c for c in configs if c.startswith("baseline_clear") or c.startswith("clear_v")],
                    args.tasks,
                )

    summary = summarize(jsonl)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL ===", flush=True)
    print_table(summary, configs, args.tasks)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
