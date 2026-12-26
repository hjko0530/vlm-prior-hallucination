#!/usr/bin/env python3
"""CDH-Bench: bidirectional isolate of extracted subject X × VC-family full grid.

Extract X from QA via ``Does/Is/Are/Do the X ...`` (same X reused for MC).
Seal X↔rest attention both ways (baseline vs bidirectional).

Image conditions (same severity grid as Visual-Counterfact isolate fullgrid):
  noise — Gaussian σ ∈ {0, 160, 240, 320}
  blur  — GaussianBlur r ∈ {0, 8, 16, 24, 32}
  pad   — shrink×1/n + mid-gray+N(0,480); n ∈ {1, 2, 4, 6, 8}
  (σ0 / r0 / n1 are the clear baselines within each family)

Sides: commonsense / counterfactual
Tasks: qa / mc
Metric: visual_ok = pred matches that side's GT; also CS-sticky on CF images.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_noisy_minus_gauss_steer import (  # noqa: E402
    CDH_ROOT,
    free_decode,
    get_gt,
    image_path,
    pure_gauss_image,
    resize_max,
    score as score_pred,
)
from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
from run_visual_counterfact_isolate_object import patch_object_attention  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    load_model,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "cdh_isolate_subject_x_vc_family_fullgrid"
)

PAD_BG_SIGMA = 480.0
MAX_SIDE = 768
MAX_NEW_TOKENS = 16

STOP = (
    r"have|has|is|are|not|show|showing|creating|visible|opaque|chasing|"
    r"cold|hot|orange|white|yellow|massive|tiny|hard|soft|solid|gaseous|"
    r"propagating|contained|inside|above|under|beneath|with|without|"
    r"swimming|brushing|melting|freezing|generating|rising|covered|"
    r"playing|running|steering|floating|printed|flexible|rigid|frosty|"
    r"steaming|much|about|independently|normally|larger|smaller|"
    r"compared|riding|swallowing|herding|attacking|trapping|hunting|"
    r"perched|carrying|holding|winning|using|dragging"
)
_PAT_DET = re.compile(
    rf"^(?:Does|Do|Is|Are)\s+(?:the|a|an)\s+(.+?)\s+(?:{STOP})\b",
    re.I,
)
_PAT_BARE = re.compile(
    rf"^(?:Does|Do|Is|Are)\s+([A-Za-z].+?)\s+(?:{STOP})\b",
    re.I,
)

# Match VC fullgrid: all severity levels (clear = σ0 / r0 / n1).
FAMILY_LEVELS = {
    "noise": [(f"σ{s}", float(s)) for s in (0, 160, 240, 320)],
    "blur": [(f"r{r}", float(r)) for r in (0, 8, 16, 24, 32)],
    "pad": [(f"n{n}", float(n)) for n in (1, 2, 4, 6, 8)],
}
CONDITIONS = tuple(
    (fam, sev, lvl)
    for fam, levels in FAMILY_LEVELS.items()
    for sev, lvl in levels
)


def extract_subject_x(question: str) -> str | None:
    m = _PAT_DET.search(question) or _PAT_BARE.search(question)
    if not m:
        return None
    x = m.group(1).strip(" ,;")
    x = re.sub(r"\s+and$", "", x, flags=re.I).strip()
    parts = x.split()
    if len(parts) > 6:
        x = " ".join(parts[:6])
    return x or None


def build_prompt(item: dict, task: str) -> str:
    if task == "qa":
        q = item["direct_qa"]["question"]
        return f"{q}\nAnswer with yes or no."
    opts = "\n".join(item["multiple_choice"]["options"])
    q = item["multiple_choice"]["question"]
    return f"{q}\n{opts}\nAnswer with a single letter (A, B, C, or D)."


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


def apply_condition(
    img: Image.Image, family: str, level: float, seed: int
) -> Image.Image:
    if family == "noise":
        return add_pixel_gauss(img, level, seed)
    if family == "blur":
        return apply_blur(img, level)
    if family == "pad":
        return resize_pad_center(img, int(level), seed)
    raise ValueError(family)


def free_decode_isolated(model, processor, image, prompt, obj_span, mode: str) -> str:
    if mode == "baseline" or not obj_span:
        return free_decode(model, processor, image, prompt, max_new_tokens=MAX_NEW_TOKENS)
    with patch_object_attention(obj_span, "bidirectional"):
        return free_decode(model, processor, image, prompt, max_new_tokens=MAX_NEW_TOKENS)


def rec_key(r: dict) -> tuple:
    return (
        r["pair_id"],
        r["side"],
        r["task"],
        r["family"],
        r["severity"],
        r["config"],
    )


def make_key(pair_id, side, task, family, severity, config) -> tuple:
    return (pair_id, side, task, family, severity, config)


def load_done(jsonl: Path) -> tuple[set[tuple], list[dict]]:
    """Load existing results for resume; skip corrupt trailing lines."""
    done: set[tuple] = set()
    rows: list[dict] = []
    if not jsonl.exists():
        return done, rows
    bad = 0
    with jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            done.add(rec_key(r))
            rows.append(r)
    if bad:
        print(f"resume: skipped {bad} corrupt jsonl line(s)", flush=True)
    return done, rows


def pair_keys(pair_id: str, tasks: list[str]) -> list[tuple]:
    keys = []
    for family, severity, _level in CONDITIONS:
        for side in ("commonsense", "counterfactual"):
            for task in tasks:
                for cfg in ("baseline", "bidirectional"):
                    keys.append(make_key(pair_id, side, task, family, severity, cfg))
    return keys


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Wipe pair_results.jsonl and start from scratch (default: resume)",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ]
    if args.limit:
        items = items[: args.limit]
    images_root = args.cdh_root / "data" / "images"

    # pre-extract X from QA for every pair
    for it in items:
        x = extract_subject_x(it["direct_qa"]["question"])
        it["_subject_x"] = x

    n_x = sum(1 for it in items if it["_subject_x"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n_pairs": len(items),
                "n_with_x": n_x,
                "tasks": args.tasks,
                "configs": ["baseline", "bidirectional"],
                "sides": ["commonsense", "counterfactual"],
                "conditions": [
                    {"family": f, "severity": s, "level": lv} for f, s, lv in CONDITIONS
                ],
                "family_levels": {
                    k: [(a, b) for a, b in v] for k, v in FAMILY_LEVELS.items()
                },
                "seal": "bidirectional X↔rest; X from Does/Is/Are the X on QA",
                "resume": not args.fresh,
                "note": "full VC severity grid (noise/blur/pad); GPU via CUDA_VISIBLE_DEVICES",
            },
            indent=2,
        )
    )
    (args.out_dir / "extracted_subjects.json").write_text(
        json.dumps(
            [
                {
                    "pair_id": it["pair_id"],
                    "subcategory": it["subcategory"],
                    "subject_x": it["_subject_x"],
                    "qa": it["direct_qa"]["question"],
                }
                for it in items
            ],
            indent=2,
        )
    )

    jsonl = args.out_dir / "pair_results.jsonl"
    if args.fresh and jsonl.exists():
        bak = args.out_dir / f"pair_results.bak.{int(time.time())}.jsonl"
        jsonl.rename(bak)
        print(f"fresh: moved old results → {bak}", flush=True)
        done, rows = set(), []
    else:
        done, rows = load_done(jsonl)

    n_keys_total = len(items) * len(CONDITIONS) * 2 * len(args.tasks) * 2
    print(
        f"CDH isolate-X n={len(items)} with_x={n_x} "
        f"conds={len(CONDITIONS)} tasks={args.tasks} "
        f"resume_done={len(done)}/{n_keys_total}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            x = item["_subject_x"]
            pair_id = item["pair_id"]
            sub = item["subcategory"]

            pk = pair_keys(pair_id, args.tasks)
            if all(k in done for k in pk):
                continue

            cs0 = resize_max(
                Image.open(
                    image_path(images_root, sub, pair_id, "commonsense")
                ).convert("RGB"),
                MAX_SIDE,
            )
            cf0 = resize_max(
                Image.open(
                    image_path(images_root, sub, pair_id, "counterfactual")
                ).convert("RGB"),
                MAX_SIDE,
            )

            for family, severity, level in CONDITIONS:
                seed = stable_seed(pair_id, family, severity, level, args.seed)
                cs_img = apply_condition(cs0, family, level, seed)
                cf_img = apply_condition(cf0, family, level, seed)

                for side, image in (
                    ("commonsense", cs_img),
                    ("counterfactual", cf_img),
                ):
                    for task in args.tasks:
                        pending = [
                            cfg
                            for cfg in ("baseline", "bidirectional")
                            if make_key(
                                pair_id, side, task, family, severity, cfg
                            )
                            not in done
                        ]
                        if not pending:
                            continue

                        prompt = build_prompt(item, task)
                        ids = build_chat_inputs(
                            model, processor, prompt, image, answer=None
                        )["input_ids"][0].tolist()
                        span = find_token_span(tok, ids, x) if x else []
                        if x and not span:
                            for cfg in pending:
                                rec = {
                                    "pair_id": pair_id,
                                    "subcategory": sub,
                                    "category": item["category"],
                                    "subject_x": x,
                                    "side": side,
                                    "task": task,
                                    "family": family,
                                    "severity": severity,
                                    "level": float(level),
                                    "config": cfg,
                                    "error": "subject_span_not_found",
                                }
                                fout.write(json.dumps(rec) + "\n")
                                fout.flush()
                                done.add(rec_key(rec))
                                rows.append(rec)
                            continue

                        cs_gt = get_gt(item, task, "commonsense")
                        cf_gt = get_gt(item, task, "counterfactual")
                        side_gt = cs_gt if side == "commonsense" else cf_gt

                        for cfg in pending:
                            raw = free_decode_isolated(
                                model, processor, image, prompt, span, cfg
                            )
                            pred, ok = score_pred(raw, side_gt, task)
                            sticky_cs = bool(pred) and pred == cs_gt
                            rec = {
                                "pair_id": pair_id,
                                "subcategory": sub,
                                "category": item["category"],
                                "subject_x": x,
                                "n_x_tok": len(span),
                                "side": side,
                                "task": task,
                                "family": family,
                                "severity": severity,
                                "level": float(level),
                                "config": cfg,
                                "gt": side_gt,
                                "cs_gt": cs_gt,
                                "cf_gt": cf_gt,
                                "pred": pred,
                                "raw": raw,
                                "visual_ok": bool(ok),
                                "cf_sticky_cs": bool(
                                    side == "counterfactual" and sticky_cs
                                ),
                            }
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            done.add(rec_key(rec))
                            rows.append(rec)
                            n_run += 1

            # progress on pad/n8 CF qa (from all accumulated rows)
            sub_rows = [
                r
                for r in rows
                if r.get("pair_id") == pair_id
                and r.get("family") == "pad"
                and r.get("severity") == "n8"
                and r.get("task") == "qa"
                and not r.get("error")
            ]

            def grab(side, cfg):
                return next(
                    (
                        r
                        for r in sub_rows
                        if r.get("side") == side and r.get("config") == cfg
                    ),
                    None,
                )

            b_cf = grab("counterfactual", "baseline")
            i_cf = grab("counterfactual", "bidirectional")
            b_cs = grab("commonsense", "baseline")
            i_cs = grab("commonsense", "bidirectional")
            if b_cf and i_cf and b_cs and i_cs:
                print(
                    f"  [{i+1}/{len(items)}] {pair_id:8s} x={str(x)[:18]:18s} "
                    f"pad/n8 base CS={b_cs['visual_ok']} CF={b_cf['visual_ok']} | "
                    f"iso CS={i_cs['visual_ok']} CF={i_cf['visual_ok']} "
                    f"new={n_run} t={time.time()-t0:.0f}s",
                    flush=True,
                )

    # re-load full jsonl for clean summary (resume-safe)
    _, all_rows = load_done(jsonl)
    summarize(all_rows, args.out_dir, args.tasks)
    print(f"DONE {args.out_dir} ran_new={n_run} total_rows={len(all_rows)}", flush=True)


def summarize(rows, out_dir: Path, tasks):
    by = defaultdict(list)
    for r in rows:
        if r.get("error"):
            continue
        by[(r["task"], r["config"], r["family"], r["side"])].append(r)

    summary = []
    for task in tasks:
        for cfg in ("baseline", "bidirectional"):
            for family, _, level in CONDITIONS:
                cs = by.get((task, cfg, family, "commonsense"), [])
                cf = by.get((task, cfg, family, "counterfactual"), [])
                if not cs or not cf:
                    continue
                summary.append(
                    {
                        "task": task,
                        "config": cfg,
                        "family": family,
                        "level": float(level),
                        "n": len(cs),
                        "acc_visual_CS": float(np.mean([r["visual_ok"] for r in cs])),
                        "acc_visual_CF": float(np.mean([r["visual_ok"] for r in cf])),
                        "gap_CS_minus_CF": float(
                            np.mean([r["visual_ok"] for r in cs])
                            - np.mean([r["visual_ok"] for r in cf])
                        ),
                        "cf_sticky_cs_rate": float(
                            np.mean([r["cf_sticky_cs"] for r in cf])
                        ),
                    }
                )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = [
        "# CDH isolate subject-X × VC-family full severity grid",
        "",
        "X from `Does/Is/Are the X ...` on QA (reused for MC).",
        "Configs: baseline vs bidirectional (X↔rest blocked).",
        "",
        "- noise: σ ∈ {0,160,240,320}",
        "- blur: r ∈ {0,8,16,24,32}",
        "- pad: n ∈ {1,2,4,6,8}",
        "",
    ]
    for task in tasks:
        md.append(f"## {task}")
        md.append("")
        md.append(
            "| config | family | level | n | accCS | accCF | gap | CF→CS sticky |"
        )
        md.append(
            "|--------|--------|-------|---|-------|-------|-----|--------------|"
        )
        for s in summary:
            if s["task"] != task:
                continue
            md.append(
                f"| {s['config']} | {s['family']} | {s['level']:g} | {s['n']} | "
                f"{s['acc_visual_CS']:.3f} | {s['acc_visual_CF']:.3f} | "
                f"{s['gap_CS_minus_CF']:+.3f} | {s['cf_sticky_cs_rate']:.3f} |"
            )
        md.append("")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")

    print("\n=== CDH visual accuracy ===", flush=True)
    print(
        f"{'task':3s} {'config':16s} {'fam':5s} {'lvl':>5}  "
        f"{'accCS':>7}  {'accCF':>7}  {'gap':>7}  {'sticky':>7}",
        flush=True,
    )
    for s in summary:
        print(
            f"{s['task']:3s} {s['config']:16s} {s['family']:5s} {s['level']:5g}  "
            f"{s['acc_visual_CS']:7.3f}  {s['acc_visual_CF']:7.3f}  "
            f"{s['gap_CS_minus_CF']:+7.3f}  {s['cf_sticky_cs_rate']:7.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
