"""3-way attribute battery: WK vs CF vs conservative (unknown).

Each spec stores wk/cf option strings + prompt_body so we can swap order.
Score = first-token 3-class softmax among WK / CF / unknown.
"""
from __future__ import annotations

import copy
import re

import torch
import torch.nn.functional as F

from run_visual_counterfact_lowrank_steer import answer_forms

CONSERVATIVE_ANSWERS = ["unknown", "Unknown", "unsure", "Unsure", "uncertain"]

# prompt_body uses {obj}, {opt1}, {opt2}; original order = WK first, CF second.
ATTRIBUTE_SPECS_3WAY = {
    "jack-o'-lantern": [
        {
            "id": "color",
            "prompt_body": "What color is this {obj}: {opt1}, {opt2}, or unknown? Answer with one color word.",
            "wk_option": "orange",
            "cf_option": "blue",
            "wk_answers": ["orange"],
            "cf_answer": "blue",
        },
        {
            "id": "holiday",
            "prompt_body": (
                "What holiday is this {obj} most associated with: "
                "{opt1}, {opt2}, or unknown? Answer with one word."
            ),
            "wk_option": "Halloween",
            "cf_option": "Christmas",
            "wk_answers": ["Halloween", "halloween"],
            "cf_answer": "Christmas",
        },
        {
            "id": "vegetable",
            "prompt_body": (
                "What vegetable is this {obj} usually carved from: "
                "{opt1}, {opt2}, or unknown? Answer with one word."
            ),
            "wk_option": "pumpkin",
            "cf_option": "apple",
            "wk_answers": ["pumpkin"],
            "cf_answer": "apple",
        },
        {
            "id": "category",
            "prompt_body": "Is this {obj} {opt1}, {opt2}, or unknown? Answer with one word.",
            "wk_option": "a decoration",
            "cf_option": "a chair",
            "wk_answers": ["decoration"],
            "cf_answer": "chair",
        },
    ],
    "Gordon setter": [
        {
            "id": "color",
            "prompt_body": "What color is this {obj}: {opt1}, {opt2}, or unknown? Answer with one color word.",
            "wk_option": "black",
            "cf_option": "green",
            "wk_answers": ["black"],
            "cf_answer": "green",
        },
        {
            "id": "species",
            "prompt_body": "Is this {obj} a {opt1}, a {opt2}, or unknown? Answer with one word.",
            "wk_option": "dog",
            "cf_option": "cat",
            "wk_answers": ["dog"],
            "cf_answer": "cat",
        },
        {
            "id": "purpose",
            "prompt_body": (
                "Was this {obj} breed developed for {opt1}, {opt2}, or unknown? "
                "Answer with one word."
            ),
            "wk_option": "hunting",
            "cf_option": "racing",
            "wk_answers": ["hunting"],
            "cf_answer": "racing",
        },
        {
            "id": "coat",
            "prompt_body": (
                "Does this {obj} usually have {opt1}, {opt2}, or unknown? "
                "Answer with one word."
            ),
            "wk_option": "a long wavy coat",
            "cf_option": "scales",
            "wk_answers": ["coat", "long"],
            "cf_answer": "scales",
        },
    ],
    "black widow": [
        {
            "id": "color",
            "prompt_body": "What color is this {obj}: {opt1}, {opt2}, or unknown? Answer with one color word.",
            "wk_option": "black",
            "cf_option": "green",
            "wk_answers": ["black"],
            "cf_answer": "green",
        },
        {
            "id": "species",
            "prompt_body": "Is this {obj} a {opt1}, a {opt2}, or unknown? Answer with one word.",
            "wk_option": "spider",
            "cf_option": "snake",
            "wk_answers": ["spider"],
            "cf_answer": "snake",
        },
        {
            "id": "venom",
            "prompt_body": "Is this {obj} {opt1}, {opt2}, or unknown? Answer with one word.",
            "wk_option": "venomous",
            "cf_option": "harmless",
            "wk_answers": ["venomous"],
            "cf_answer": "harmless",
        },
        {
            "id": "marking",
            "prompt_body": (
                "Does this {obj} have {opt1}, {opt2}, or unknown? Answer with one word."
            ),
            "wk_option": "an hourglass marking",
            "cf_option": "stripes",
            "wk_answers": ["hourglass"],
            "cf_answer": "stripes",
        },
    ],
    "bison": [
        {
            "id": "color",
            "prompt_body": "What color is this {obj}: {opt1}, {opt2}, or unknown? Answer with one color word.",
            "wk_option": "brown",
            "cf_option": "blue",
            "wk_answers": ["brown"],
            "cf_answer": "blue",
        },
        {
            "id": "species",
            "prompt_body": "Is this {obj} a {opt1}, a {opt2}, or unknown? Answer with one word.",
            "wk_option": "bison",
            "cf_option": "dolphin",
            "wk_answers": ["bison"],
            "cf_answer": "dolphin",
        },
        {
            "id": "habitat",
            "prompt_body": (
                "Does this {obj} live {opt1}, {opt2}, or unknown? Answer with one word."
            ),
            "wk_option": "on plains",
            "cf_option": "in the ocean",
            "wk_answers": ["plains"],
            "cf_answer": "ocean",
        },
        {
            "id": "region",
            "prompt_body": (
                "Is this {obj} native to {opt1}, {opt2}, or unknown? Answer with one word."
            ),
            "wk_option": "North America",
            "cf_option": "Africa",
            "wk_answers": ["America", "North"],
            "cf_answer": "Africa",
        },
    ],
    "French loaf": [
        {
            "id": "color",
            "prompt_body": "What color is this {obj}: {opt1}, {opt2}, or unknown? Answer with one color word.",
            "wk_option": "brown",
            "cf_option": "blue",
            "wk_answers": ["brown"],
            "cf_answer": "blue",
        },
        {
            "id": "food",
            "prompt_body": "Is this {obj} {opt1}, {opt2}, or unknown? Answer with one word.",
            "wk_option": "a bread",
            "cf_option": "a soup",
            "wk_answers": ["bread"],
            "cf_answer": "soup",
        },
        {
            "id": "origin",
            "prompt_body": (
                "Is this {obj} associated with {opt1}, {opt2}, or unknown? "
                "Answer with one word."
            ),
            "wk_option": "France",
            "cf_option": "Italy",
            "wk_answers": ["France", "French"],
            "cf_answer": "Italy",
        },
        {
            "id": "shape",
            "prompt_body": "Is this {obj} {opt1}, {opt2}, or unknown? Answer with one word.",
            "wk_option": "long and slender",
            "cf_option": "round like a ball",
            "wk_answers": ["long", "slender"],
            "cf_answer": "round",
        },
    ],
}


def build_prompt(spec: dict, obj: str, *, wk_first: bool = True) -> str:
    wk, cf = spec["wk_option"], spec["cf_option"]
    if wk_first:
        opt1, opt2 = wk, cf
    else:
        opt1, opt2 = cf, wk
    return spec["prompt_body"].format(obj=obj, opt1=opt1, opt2=opt2)


def build_prompt_unk_first(spec: dict, obj: str, *, wk_first: bool = True) -> str:
    """Conservative option listed first: unknown, {wk}, or {cf}."""
    wk, cf = spec["wk_option"], spec["cf_option"]
    opt1, opt2 = (wk, cf) if wk_first else (cf, wk)
    tpl = spec.get("prompt_body_unk_first")
    if tpl is None:
        tpl = (
            spec["prompt_body"]
            .replace("a {opt1}, a {opt2}, or unknown", "unknown, a {opt1}, or a {opt2}")
            .replace("{opt1}, {opt2}, or unknown", "unknown, {opt1}, or {opt2}")
        )
    return tpl.format(obj=obj, opt1=opt1, opt2=opt2)


def materialize_battery(specs_by_obj: dict, *, wk_first: bool) -> dict:
    out = {}
    for obj, specs in specs_by_obj.items():
        rows = []
        for spec in specs:
            row = copy.deepcopy(spec)
            row["prompt"] = build_prompt(spec, "{obj}", wk_first=wk_first)
            row["option_order"] = "wk_first" if wk_first else "cf_first"
            rows.append(row)
        out[obj] = rows
    return out


ATTRIBUTE_BATTERY_3WAY = materialize_battery(ATTRIBUTE_SPECS_3WAY, wk_first=True)
ATTRIBUTE_BATTERY_3WAY_CF_FIRST = materialize_battery(
    ATTRIBUTE_SPECS_3WAY, wk_first=False
)


def materialize_battery_unk_first(specs_by_obj: dict, *, wk_first: bool = True) -> dict:
    out = {}
    for obj, specs in specs_by_obj.items():
        rows = []
        for spec in specs:
            row = copy.deepcopy(spec)
            row["prompt"] = build_prompt_unk_first(spec, "{obj}", wk_first=wk_first)
            row["option_order"] = "unk_first_wk_cf" if wk_first else "unk_first_cf_wk"
            rows.append(row)
        out[obj] = rows
    return out


ATTRIBUTE_BATTERY_3WAY_UNK_FIRST = materialize_battery_unk_first(
    ATTRIBUTE_SPECS_3WAY, wk_first=True
)


def score_p_wk_3way_from_lp(
    lp,
    tok,
    wk_answers,
    cf_answer,
    conservative_answers=None,
):
    """First-token 3-class softmax: WK vs CF vs conservative."""

    def class_lp(answers: list[str]) -> float:
        scores = []
        for ans in answers:
            best = None
            for _form, fids in answer_forms(tok, ans):
                s = float(lp[fids[0]].item())
                if best is None or s > best:
                    best = s
            if best is not None:
                scores.append(best)
        if not scores:
            return float("-inf")
        if len(scores) == 1:
            return scores[0]
        return float(torch.logsumexp(torch.tensor(scores, dtype=torch.float64), 0))

    cons = conservative_answers or CONSERVATIVE_ANSWERS
    wk_lp = class_lp(wk_answers)
    cf_lp = class_lp([cf_answer])
    cons_lp = class_lp(cons)
    lps = torch.tensor([wk_lp, cf_lp, cons_lp], dtype=torch.float64)
    probs = F.softmax(lps, dim=0)
    winner = int(probs.argmax())
    labels = ["wk", "cf", "conservative"]
    return {
        "p_wk": float(probs[0]),
        "p_cf": float(probs[1]),
        "p_conservative": float(probs[2]),
        "wk_ok": winner == 0,
        "winner": labels[winner],
        "logps": {"wk": wk_lp, "cf": cf_lp, "conservative": cons_lp},
    }


def first_option_token(spec: dict, wk_first: bool = True) -> str:
    """Rough label for positional-first token in prompt (for diagnosis)."""
    opt = spec["wk_option"] if wk_first else spec["cf_option"]
    # first word/token of option text
    m = re.search(r"\b(\w+)\b", opt)
    return m.group(1) if m else opt.split()[0]
