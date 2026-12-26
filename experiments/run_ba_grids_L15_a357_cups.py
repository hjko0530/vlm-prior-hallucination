#!/usr/bin/env python3
"""
Before/after grids for red−gauss480 L15 α∈{3.5,5,7} on cup_on / cup_under.

Keeps σ from the first answer flip (top1_lp) or |ΔP|≥20%, whichever comes first,
then that level and all larger — tendency stacked bars show prob change.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(
    HERE,
    "unclear_experiments_qwen2.5",
    "steer_red_minus_gauss480_trueimg_free",
    "L15_a3.5_5_7_cups",
)
STIM = {
    "cup_on_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_on_noise", "stimuli"
    ),
    "cup_under_noise": os.path.join(
        HERE, "unclear_experiments_qwen2.5", "steer_red_trueimg_free", "cup_under_noise", "stimuli"
    ),
}
OUT = os.path.join(ROOT, "before_after")
HS = "15"
ALPHAS = ["3.5", "5.0", "7.0"]
THRESH = 0.20
COLORS = {"on": (40, 120, 220), "under": (220, 80, 40)}


def fonts():
    try:
        return (
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f, f


def stim_path(task: str, sigma: int) -> str:
    d = STIM[task]
    return os.path.join(d, "clear.png" if sigma == 0 else f"noise_s{int(sigma):03d}.png")


def tendency_pair(r: dict) -> Tuple[str, float, str, float]:
    ton, tun = float(r["tendency_on"]), float(r["tendency_under"])
    if ton >= tun:
        return "on", ton, "under", tun
    return "under", tun, "on", ton


def pack(r: dict, task: str, sigma: int) -> dict:
    path = r.get("image") if r.get("image") and os.path.isfile(r["image"]) else stim_path(task, sigma)
    return {
        "image": path,
        "tendency_on": float(r["tendency_on"]),
        "tendency_under": float(r["tendency_under"]),
        "top1_lp": r["top1_lp"],
        "free_text": r.get("free_text", ""),
        "delta_prob_on": float(r.get("delta_prob_on", 0.0)),
        "delta_prob_under": float(r.get("delta_prob_under", 0.0)),
    }


def select_sigmas(base: Dict[int, dict], ste: Dict[int, dict]) -> List[int]:
    keys = sorted(k for k in base if k in ste)
    start = None
    for k in keys:
        flip = base[k]["top1_lp"] != ste[k]["top1_lp"]
        d_on = abs(ste[k]["prob_on"] - base[k]["prob_on"])
        d_un = abs(ste[k]["prob_under"] - base[k]["prob_under"])
        if flip or d_on >= THRESH or d_un >= THRESH:
            start = k
            break
    if start is None:
        return keys  # show all if nothing crosses threshold
    return [k for k in keys if k >= start]


def draw_ba_grid(before, after, sigmas, title, out_stem, cell_w=140, cell_h=118, bar_h=28):
    font, font_sm, font_title = fonts()
    n_cols = len(sigmas)
    # shrink cells if many columns
    if n_cols > 8:
        cell_w = 118
        cell_h = 100
        font_sm = fonts()[1]
    left_margin, top_margin, gap = 78, 58, 6
    W = left_margin + n_cols * cell_w + (n_cols - 1) * gap + 16
    H = top_margin + 2 * (cell_h + bar_h) + gap + 16
    canvas = Image.new("RGB", (W, H), (32, 34, 38))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), title, fill=(240, 240, 240), font=font_title)

    for j, s in enumerate(sigmas):
        x = left_margin + j * (cell_w + gap)
        lab = "clear" if s == 0 else f"σ={s}"
        draw.text((x + 4, top_margin - 22), lab, fill=(200, 200, 200), font=font_sm)

    for i, (rlabel, cells) in enumerate([("before", before), ("after", after)]):
        y0 = top_margin + i * (cell_h + bar_h + gap)
        draw.text((10, y0 + cell_h // 2 - 6), rlabel, fill=(230, 230, 230), font=font)
        for j, cell in enumerate(cells):
            x = left_margin + j * (cell_w + gap)
            y = y0
            img = Image.open(cell["image"]).convert("RGB").resize(
                (cell_w, cell_h), Image.Resampling.LANCZOS
            )
            canvas.paste(img, (x, y))

            top1, p1, top2, p2 = tendency_pair(cell)
            by = y + cell_h
            w1 = max(1, min(cell_w, int(round(cell_w * p1))))
            draw.rectangle([x, by, x + w1 - 1, by + bar_h - 1], fill=COLORS[top1])
            if cell_w - w1 > 0:
                draw.rectangle(
                    [x + w1, by, x + cell_w - 1, by + bar_h - 1], fill=COLORS[top2]
                )
            if p2 >= 0.08:
                label = f"{top1} {p1*100:.0f}% | {top2} {p2*100:.0f}%"
            else:
                label = f"{top1} {p1*100:.0f}%"
            draw.text((x + 4, by + 7), label, fill=(255, 255, 255), font=font_sm)

            # red border if answer flipped (after row only, compare via free/top stored)
            border = (90, 90, 90)
            if i == 1 and before[j]["top1_lp"] != cell["top1_lp"]:
                border = (220, 180, 60)  # highlight flip columns
            draw.rectangle(
                [x, y, x + cell_w - 1, y + cell_h + bar_h - 1],
                outline=border,
                width=2,
            )

    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    png, jpg = out_stem + ".png", out_stem + ".jpg"
    canvas.save(png)
    canvas.convert("RGB").save(jpg, quality=92)
    print(f"wrote {jpg}  cols={[('clear' if s==0 else f'σ={s}') for s in sigmas]}")


def run_one(task: str, alpha: str):
    d = json.load(open(os.path.join(ROOT, task, "results.json")))
    base = {int(r["sigma"]): r for r in d["baseline"]}
    ste = {int(r["sigma"]): r for r in d["steered"][HS][alpha]}
    kept = select_sigmas(base, ste)
    flips = [k for k in kept if base[k]["top1_lp"] != ste[k]["top1_lp"]]
    before = [pack(base[k], task, k) for k in kept]
    after = [pack(ste[k], task, k) for k in kept]
    # attach top1_lp on before packs
    for i, k in enumerate(kept):
        before[i]["top1_lp"] = base[k]["top1_lp"]
        after[i]["top1_lp"] = ste[k]["top1_lp"]

    nice = task.replace("_noise", "").replace("_", " ")
    a_lab = alpha.rstrip("0").rstrip(".") if "." in alpha else alpha
    tag = "flip+ΔP" if flips else "|ΔP|≥20%"
    title = f"{nice} · noise · before vs after (L{HS} α={a_lab}, {tag})"
    stem = os.path.join(OUT, f"{task}_L15_a{a_lab.replace('.', 'p')}_ba")
    draw_ba_grid(before, after, kept, title, stem)

    # compact flip-only grid when flips exist
    if flips:
        # include first flip and all larger (already in kept from flip start), but if
        # kept started from ΔP before flip, make a dedicated flip-from grid
        start = flips[0]
        kf = [k for k in kept if k >= start]
        if kf != kept:
            before_f = [pack(base[k], task, k) for k in kf]
            after_f = [pack(ste[k], task, k) for k in kf]
            for i, k in enumerate(kf):
                before_f[i]["top1_lp"] = base[k]["top1_lp"]
                after_f[i]["top1_lp"] = ste[k]["top1_lp"]
            title_f = f"{nice} · noise · before vs after (L{HS} α={a_lab}, answer flip)"
            stem_f = os.path.join(OUT, f"{task}_L15_a{a_lab.replace('.', 'p')}_flip_ba")
            draw_ba_grid(before_f, after_f, kf, title_f, stem_f)


def main():
    os.makedirs(OUT, exist_ok=True)
    for task in ["cup_on_noise", "cup_under_noise"]:
        for a in ALPHAS:
            run_one(task, a)
    print("DONE", OUT)


if __name__ == "__main__":
    main()
