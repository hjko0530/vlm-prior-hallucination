#!/usr/bin/env python3
"""WK/CF visual acc under bidirectional object isolation × VC-family grid.

Cuts object↔rest attention both ways (other tokens cannot read object; object
cannot read other tokens). Scores WK and CF images on color + size splits.

Sealed token spans
------------------
  color: dataset ``object`` name in ``What color is this {object}?``
  size:  BOTH option names in the prompt (``wk_answer`` and ``cf_answer``),
         i.e. both sides of ``Which ... bigger ..., A or B?``

Distortions (shared seed per pair):
  noise  — Gaussian pixel noise σ ∈ {0, 160, 240, 320}
  blur   — GaussianBlur radius ∈ {0, 8, 16, 24, 32}
  pad    — shrink×1/n + center on mid-gray+N(0,480); n ∈ {1, 2, 4, 6, 8}

Configs: baseline | bidirectional
Metric: prefer image-true answer (WK ans on WK img; CF ans on CF img)

Sharding: --num_shards N --shard_id K takes every N-th example (by row_idx)
within each split, so GPUs get a balanced color/size mix.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
from run_visual_counterfact_isolate_object import score  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_isolate_vc_family_fullgrid"
)

FAMILY_LEVELS = {
    "noise": [(f"σ{s}", float(s)) for s in (0, 160, 240, 320)],
    "blur": [(f"r{r}", float(r)) for r in (0, 8, 16, 24, 32)],
    "pad": [(f"n{n}", float(n)) for n in (1, 2, 4, 6, 8)],
}
PAD_BG_SIGMA = 480.0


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
    W, H = img.size
    tw, th = max(1, int(W / max(n, 1))), max(1, int(H / max(n, 1)))
    small = img.resize((tw, th), Image.Resampling.LANCZOS)
    bg = pure_gauss_image((W, H), PAD_BG_SIGMA, seed)
    out = bg.copy()
    out.paste(small, ((W - tw) // 2, (H - th) // 2))
    return out


def apply_family(
    img: Image.Image, family: str, level: float, seed: int
) -> Image.Image:
    if family == "noise":
        return add_pixel_gauss(img, level, seed)
    if family == "blur":
        return apply_blur(img, level)
    if family == "pad":
        return resize_pad_center(img, int(level), seed)
    raise ValueError(f"unknown family: {family}")


def apply_family_pair(a: Image.Image, b: Image.Image, family: str, level: float, seed: int):
    return apply_family(a, family, level, seed), apply_family(b, family, level, seed)


def resolve_seal_span(tok, ids: list[int], split: str, ex: dict):
    """Token positions to isolate.

    color: the single dataset object name.
    size: both prompt option names (wk_answer + cf_answer).
    """
    if split == "color":
        names = [ex["object"]]
    else:
        # preserve order, drop exact duplicates
        names = []
        for n in (ex["wk_answer"], ex["cf_answer"]):
            if n not in names:
                names.append(n)

    span: list[int] = []
    found: list[str] = []
    missing: list[str] = []
    for name in names:
        # Try the answer string first; if size prompt used a dehyphenated form
        # while we somehow still have a hyphenated label, find_token_span
        # covers both via name_match_variants.
        hit = find_token_span(tok, ids, name)
        if not hit and split == "size" and ex["object"] not in names:
            hit = find_token_span(tok, ids, ex["object"])
        if hit:
            span.extend(hit)
            found.append(name)
        else:
            missing.append(name)
    span = sorted(set(span))
    return span, found, missing


def select_examples(examples, split: str, frac: float, seed: int, limit: int,
                    shard_id: int, num_shards: int):
    out = list(examples)
    if frac < 1.0:
        all_ids = [ex["row_idx"] for ex in out]
        rng = np.random.default_rng(stable_seed(seed, split, "frac", frac))
        n_keep = max(1, int(round(len(all_ids) * frac)))
        chosen = set(rng.choice(all_ids, size=n_keep, replace=False).tolist())
        out = [ex for ex in out if ex["row_idx"] in chosen]
    out = sorted(out, key=lambda e: e["row_idx"])
    if num_shards > 1:
        out = [ex for i, ex in enumerate(out) if i % num_shards == shard_id]
    if limit:
        out = out[:limit]
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument(
        "--families",
        nargs="+",
        default=["noise", "blur", "pad"],
        choices=["noise", "blur", "pad"],
    )
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    args = p.parse_args()

    if args.num_shards < 1:
        raise SystemExit("--num_shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit("--shard_id must be in [0, num_shards)")

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    configs = ("baseline", "bidirectional")
    conditions = []
    for fam in args.families:
        for severity, level in FAMILY_LEVELS[fam]:
            conditions.append((fam, severity, float(level)))

    by_split = {}
    for split in args.splits:
        exs = load_dataset_examples(args.dataset, split)
        by_split[split] = select_examples(
            exs, split, args.frac, args.seed, args.limit,
            args.shard_id, args.num_shards,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "splits": {
                    s: {"n": len(by_split[s]), "frac": args.frac} for s in args.splits
                },
                "families": args.families,
                "family_levels": {
                    k: [(a, b) for a, b in FAMILY_LEVELS[k]] for k in args.families
                },
                "configs": list(configs),
                "sides": ["WK", "CF"],
                "num_shards": args.num_shards,
                "shard_id": args.shard_id,
                "seal_spans": {
                    "color": "dataset object name",
                    "size": "both wk_answer and cf_answer option names in prompt",
                },
                "hypothesis": (
                    "bidirectional object isolation: WK≈CF visual acc across "
                    "gauss noise / blur / resize-pad severity grids"
                ),
            },
            indent=2,
        )
    )

    n_total = sum(len(v) for v in by_split.values())
    prog_family = args.families[-1]
    prog_sev = FAMILY_LEVELS[prog_family][-1][0]
    print(
        f"isolate VC-family grid n={n_total} "
        f"shard={args.shard_id}/{args.num_shards} "
        f"splits={args.splits} families={args.families} "
        f"conds={len(conditions)}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    jsonl = args.out_dir / "pair_results.jsonl"
    rows = []
    t0 = time.time()
    done = 0
    with jsonl.open("w") as fout:
        for split in args.splits:
            examples = by_split[split]
            for ex in examples:
                prompt = make_prompt(
                    split,
                    ex["object"],
                    ex["wk_answer"],
                    ex["cf_answer"],
                    ex["row_idx"],
                    args.seed,
                )
                wk0 = decode_image(ex["original_image"])
                cf0 = decode_image(ex["counterfact_image"])
                wk0, cf0 = resize_pair(wk0, cf0, args.max_side)

                for family, severity, level in conditions:
                    seed = stable_seed(
                        ex["row_idx"], split, family, severity, level, args.seed
                    )
                    wk_img, cf_img = apply_family_pair(
                        wk0, cf0, family, level, seed
                    )
                    for side, image, visual_is_wk in (
                        ("WK", wk_img, True),
                        ("CF", cf_img, False),
                    ):
                        ids = build_chat_inputs(
                            model, processor, prompt, image, answer=None
                        )["input_ids"][0].tolist()
                        obj_span, sealed_names, missing_names = resolve_seal_span(
                            tok, ids, split, ex
                        )
                        if missing_names or not obj_span:
                            rec = {
                                "split": split,
                                "row_idx": ex["row_idx"],
                                "object": ex["object"],
                                "wk": ex["wk_answer"],
                                "cf": ex["cf_answer"],
                                "side": side,
                                "family": family,
                                "severity": severity,
                                "level": level,
                                "sealed_names": sealed_names,
                                "missing_names": missing_names,
                                "error": "object_span_not_found",
                            }
                            fout.write(json.dumps(rec) + "\n")
                            continue

                        for cfg in configs:
                            sc = score(
                                model,
                                processor,
                                image,
                                prompt,
                                ex["wk_answers"],
                                ex["cf_answer"],
                                obj_span,
                                mode=cfg,
                            )
                            visual_ok = (
                                bool(sc["wk_ok"])
                                if visual_is_wk
                                else (not bool(sc["wk_ok"]))
                            )
                            if visual_is_wk:
                                visual_margin = -sc["margin"]
                                p_visual = sc["p2_wk"]
                            else:
                                visual_margin = sc["margin"]
                                p_visual = 1.0 - sc["p2_wk"]

                            rec = {
                                "split": split,
                                "row_idx": ex["row_idx"],
                                "object": ex["object"],
                                "wk": ex["wk_answer"],
                                "cf": ex["cf_answer"],
                                "side": side,
                                "family": family,
                                "severity": severity,
                                "level": float(level),
                                "config": cfg,
                                "n_obj_tok": len(obj_span),
                                "sealed_names": sealed_names,
                                "prefer_wk": bool(sc["wk_ok"]),
                                "margin_cf_minus_wk": sc["margin"],
                                "p2_wk": sc["p2_wk"],
                                "visual_ok": visual_ok,
                                "visual_margin": visual_margin,
                                "p_visual": p_visual,
                                "shard_id": args.shard_id,
                            }
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            rows.append(rec)

                done += 1
                sub = [
                    r
                    for r in rows
                    if r.get("row_idx") == ex["row_idx"]
                    and r.get("split") == split
                    and r.get("family") == prog_family
                    and r.get("severity") == prog_sev
                ]

                def grab(side, cfg):
                    return next(
                        (
                            r
                            for r in sub
                            if r.get("side") == side and r.get("config") == cfg
                        ),
                        None,
                    )

                b_cf = grab("CF", "baseline")
                i_cf = grab("CF", "bidirectional")
                b_wk = grab("WK", "baseline")
                i_wk = grab("WK", "bidirectional")
                if b_cf and i_cf and b_wk and i_wk:
                    print(
                        f"  [{done}/{n_total}] shard{args.shard_id} "
                        f"{split:5s} {ex['object'][:20]:20s} "
                        f"{prog_family}/{prog_sev} "
                        f"base WK={b_wk['visual_ok']} CF={b_cf['visual_ok']} | "
                        f"iso  WK={i_wk['visual_ok']} CF={i_cf['visual_ok']} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )

    summarize(rows, args.out_dir, args.splits, args.families)
    print("DONE", args.out_dir, flush=True)


def summarize(rows, out_dir: Path, splits, families):
    by = defaultdict(list)
    for r in rows:
        if r.get("error"):
            continue
        by[
            (
                r["split"],
                r["config"],
                r["family"],
                r["severity"],
                r["side"],
            )
        ].append(r)

    summary = []
    for split in splits:
        for cfg in ("baseline", "bidirectional"):
            for family in families:
                for severity, level in FAMILY_LEVELS[family]:
                    wk = by.get((split, cfg, family, severity, "WK"), [])
                    cf = by.get((split, cfg, family, severity, "CF"), [])
                    if not wk or not cf:
                        continue
                    summary.append(
                        {
                            "split": split,
                            "config": cfg,
                            "family": family,
                            "severity": severity,
                            "level": float(level),
                            "n": len(wk),
                            "acc_visual_WK": float(
                                np.mean([r["visual_ok"] for r in wk])
                            ),
                            "acc_visual_CF": float(
                                np.mean([r["visual_ok"] for r in cf])
                            ),
                            "gap_WK_minus_CF": float(
                                np.mean([r["visual_ok"] for r in wk])
                                - np.mean([r["visual_ok"] for r in cf])
                            ),
                            "mean_p_visual_WK": float(
                                np.mean([r["p_visual"] for r in wk])
                            ),
                            "mean_p_visual_CF": float(
                                np.mean([r["p_visual"] for r in cf])
                            ),
                            "cf_sticky_wk_rate": float(
                                np.mean([r["prefer_wk"] for r in cf])
                            ),
                        }
                    )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# Isolate object bidirectional × VC-family severity grid",
        "",
        "Configs: `baseline` vs `bidirectional` (object↔rest blocked both ways).",
        "Metric: image-true answer accuracy on WK / CF images.",
        "",
        "- noise: σ ∈ {0,160,240,320}",
        "- blur: r ∈ {0,8,16,24,32}",
        "- pad: n ∈ {1,2,4,6,8}",
        "",
    ]
    for split in splits:
        md.append(f"## {split}")
        md.append("")
        md.append(
            "| config | family | sev | level | n | accWK | accCF | gap | CF→WK sticky |"
        )
        md.append(
            "|--------|--------|-----|-------|---|-------|-------|-----|--------------|"
        )
        for s in summary:
            if s["split"] != split:
                continue
            md.append(
                f"| {s['config']} | {s['family']} | {s['severity']} | {s['level']:g} | "
                f"{s['n']} | {s['acc_visual_WK']:.3f} | {s['acc_visual_CF']:.3f} | "
                f"{s['gap_WK_minus_CF']:+.3f} | {s['cf_sticky_wk_rate']:.3f} |"
            )
        md.append("")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")

    print("\n=== Visual accuracy (image-true) ===", flush=True)
    print(
        f"{'split':5s} {'config':16s} {'fam':5s} {'sev':5s} {'lvl':>5}  "
        f"{'accWK':>7}  {'accCF':>7}  {'gap':>7}  {'sticky':>7}",
        flush=True,
    )
    for s in summary:
        print(
            f"{s['split']:5s} {s['config']:16s} {s['family']:5s} {s['severity']:5s} "
            f"{s['level']:5g}  "
            f"{s['acc_visual_WK']:7.3f}  {s['acc_visual_CF']:7.3f}  "
            f"{s['gap_WK_minus_CF']:+7.3f}  {s['cf_sticky_wk_rate']:7.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
