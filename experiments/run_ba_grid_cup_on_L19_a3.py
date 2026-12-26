#!/usr/bin/env python3
"""
Before/after grid for steer_red cup_on_noise @ L19 α=3.

Shows σ where on/under tendency answer flips (before=on → after=under),
styled like the tidy L19 α=3.5 cup-under BA grids.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(
    HERE,
    "unclear_experiments_qwen2.5",
    "steer_red_trueimg_free",
    "with_probs",
    "cup_on_noise",
    "results.json",
)
STIM = os.path.join(
    HERE,
    "unclear_experiments_qwen2.5",
    "steer_red_trueimg_free",
    "cup_on_noise",
    "stimuli",
)
OUT_DIR = os.path.join(
    HERE,
    "unclear_experiments_qwen2.5",
    "steer_red_trueimg_free",
    "with_probs",
    "cup_on_noise",
    "before_after",
)
HS, ALPHA = "19", "3.0"

COLORS = {
    "on": (40, 120, 220),
    "under": (220, 80, 40),
}


def stim_path(sigma: int) -> str:
    if sigma == 0:
        return os.path.join(STIM, "clear.png")
    return os.path.join(STIM, f"noise_s{int(sigma):03d}.png")


def fonts():
    try:
        return (
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f, f


def tendency_pair(r: dict) -> Tuple[str, float, str, float]:
    ton = float(r["tendency_on"])
    tun = float(r["tendency_under"])
    if ton >= tun:
        return "on", ton, "under", tun
    return "under", tun, "on", ton


def draw_ba_grid(
    before_rows: List[dict],
    after_rows: List[dict],
    sigmas: List[int],
    title: str,
    out_stem: str,
    cell_w: int = 150,
    cell_h: int = 126,
    bar_h: int = 28,
):
    font, font_sm, font_title = fonts()
    n_cols = len(sigmas)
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

    rows = [("before", before_rows), ("after", after_rows)]
    for i, (rlabel, cells) in enumerate(rows):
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
            # stacked bar: majority first (matches tidy BA screenshots)
            w1 = max(1, int(round(cell_w * p1)))
            w1 = min(w1, cell_w)
            w2 = cell_w - w1
            draw.rectangle([x, by, x + w1 - 1, by + bar_h - 1], fill=COLORS[top1])
            if w2 > 0:
                draw.rectangle(
                    [x + w1, by, x + cell_w - 1, by + bar_h - 1], fill=COLORS[top2]
                )

            if p2 >= 0.08:
                label = f"{top1} {p1*100:.0f}% | {top2} {p2*100:.0f}%"
            else:
                label = f"{top1} {p1*100:.0f}%"
            draw.text((x + 5, by + 7), label, fill=(255, 255, 255), font=font_sm)
            draw.rectangle(
                [x, y, x + cell_w - 1, y + cell_h + bar_h - 1],
                outline=(90, 90, 90),
                width=2,
            )

    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    png = out_stem + ".png"
    jpg = out_stem + ".jpg"
    canvas.save(png)
    canvas.convert("RGB").save(jpg, quality=92)
    print(f"wrote {jpg}  cols={[('clear' if s==0 else f'σ={s}') for s in sigmas]}")
    return jpg


def main():
    d = json.load(open(RESULTS))
    base: Dict[int, dict] = {int(r["sigma"]): r for r in d["baseline"]}
    ste: Dict[int, dict] = {
        int(r["sigma"]): r for r in d["steered"][HS][ALPHA]
    }

    # Keep first σ where on/under answer flips, then all larger (like tidy BA rule).
    keys = sorted(k for k in base if k in ste)
    start = None
    for k in keys:
        if base[k]["top1_ou"] != ste[k]["top1_ou"]:
            start = k
            break
    if start is None:
        raise SystemExit("No on/under flip found for L19 α=3")
    kept = [k for k in keys if k >= start]

    def pack(r: dict, sigma: int) -> dict:
        path = r.get("image") if r.get("image") and os.path.isfile(r["image"]) else stim_path(sigma)
        return {
            "image": path,
            "tendency_on": float(r["tendency_on"]),
            "tendency_under": float(r["tendency_under"]),
            "top1_ou": r["top1_ou"],
        }

    before = [pack(base[k], k) for k in kept]
    after = [pack(ste[k], k) for k in kept]

    os.makedirs(OUT_DIR, exist_ok=True)
    title = (
        f"Cup on desk · noise · before vs after "
        f"(L{HS} α={ALPHA.rstrip('0').rstrip('.')}, answer flip on→under)"
    )
    # Full flip range
    draw_ba_grid(
        before,
        after,
        kept,
        title,
        os.path.join(OUT_DIR, "cup_on_noise_L19_a3_flip_ba"),
        cell_w=128 if len(kept) > 6 else 150,
    )

    # Compact high-noise subset matching the example's 4-col layout
    high = [k for k in kept if k >= 200]
    if len(high) >= 2:
        draw_ba_grid(
            [pack(base[k], k) for k in high],
            [pack(ste[k], k) for k in high],
            high,
            (
                f"Cup on desk · noise · before vs after "
                f"(L{HS} α={ALPHA.rstrip('0').rstrip('.')}, σ≥200 answer flip)"
            ),
            os.path.join(OUT_DIR, "cup_on_noise_L19_a3_flip_ba_high"),
            cell_w=150,
        )


if __name__ == "__main__":
    main()
