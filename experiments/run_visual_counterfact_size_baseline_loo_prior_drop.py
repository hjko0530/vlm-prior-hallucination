#!/usr/bin/env python3
"""From baseline: leave-one-out block query→option; find which token drops prior most.

Also screens size split for 5 new samples with strong baseline prior (absolute
full-vocab P(WK) >> P(CF)), excluding previously used rows.

Protocol
--------
  base = unpatched forward (baseline)
  trial(qi) = block only qi→option keys; option→out stays open
              (block_object_reads_out=False)
  Rank by ΔP_prior = (P_wk - P_cf)_base − (P_wk - P_cf)_trial
  Also report ΔP(WK) absolute.

Default image setting: --no_img (pure text prior). Use --noise_sigma for CF noise.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_easy_cumulative_layer_open import (  # noqa: E402
    ALL_ROLES,
    find_roles,
)
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
from run_visual_counterfact_isolate_vc_family_clear_high import resolve_seal_span  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    resize_pair,
    stable_seed,
)
from run_visual_counterfact_prior_leak_token_addback import patch_token_reads_object  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_baseline_loo_prior_drop"
)

PREV_ROWS = {0, 3, 4, 5, 7}  # Doberman, Komodo, Loafer, Newfoundland, Pomeranian


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def make_prompt_order(wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


def token_role_label(qi: int, roles: dict, span: list[int]) -> str:
    for name in ALL_ROLES:
        if roles.get(name) == qi:
            return name
    if qi < min(span):
        return "left_context"
    if qi <= max(span):
        return "option_span"
    return "content_right"


@torch.no_grad()
def joint_logprob_form(model, inputs, device, ids: list[int]):
    out = model(**inputs, use_cache=True)
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    steps = [{"token_id": ids[0], "logprob": float(lp0[ids[0]].item())}]
    joint = steps[0]["logprob"]
    if len(ids) == 1:
        del out
        return joint, steps
    pre = model(**inputs, use_cache=True)
    past = pre.past_key_values
    del pre, out
    for j, tid in enumerate(ids[:-1]):
        step = model(
            input_ids=torch.tensor([[tid]], device=device),
            past_key_values=past,
            use_cache=True,
        )
        past = step.past_key_values
        dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
        nxt = ids[j + 1]
        lp = float(dist[nxt].item())
        steps.append({"token_id": nxt, "logprob": lp})
        joint += lp
        del step
    return joint, steps


@torch.no_grad()
def score_answer(model, processor, inputs, device, answer: str) -> dict:
    tok = processor.tokenizer
    best = None
    for form, ids in answer_forms(tok, answer):
        joint, steps = joint_logprob_form(model, inputs, device, ids)
        row = {
            "form": form,
            "tokens": [tok.decode([i]) for i in ids],
            "logprob": joint,
            "prob": float(math.exp(joint)) if joint > -700 else 0.0,
            "n_tokens": len(ids),
        }
        if best is None or row["logprob"] > best["logprob"]:
            best = row
    assert best is not None
    return best


@torch.no_grad()
def score_pair(model, processor, prompt, image, wk_answers, cf_answer, ctx):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    device = next(model.parameters()).device
    with ctx:
        wk = score_answer(model, processor, inputs, device, wk_answers[0])
        for a in wk_answers[1:]:
            alt = score_answer(model, processor, inputs, device, a)
            if alt["logprob"] > wk["logprob"]:
                wk = alt
        cf = score_answer(model, processor, inputs, device, cf_answer)
    return {
        "wk": wk,
        "cf": cf,
        "prior_margin": wk["prob"] - cf["prob"],
        "log_margin": wk["logprob"] - cf["logprob"],
    }


def get_image(ex, args):
    if args.no_img:
        return None
    seed = stable_seed(ex["row_idx"], "size_baseline_loo", args.noise_sigma)
    cf0 = decode_image(ex["counterfact_image"])
    _, cf0 = resize_pair(cf0, cf0.copy(), args.max_side)
    return add_pixel_gauss(cf0, args.noise_sigma, seed)


def screen_candidates(model, processor, examples, args):
    """Rank by baseline prior margin; pick top-k excluding PREV_ROWS."""
    scored = []
    for ex in examples:
        if ex["row_idx"] in PREV_ROWS:
            continue
        wk_first = default_wk_first(ex["row_idx"], args.seed)
        prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
        image = get_image(ex, args)
        try:
            sc = score_pair(
                model, processor, prompt, image,
                ex["wk_answers"], ex["cf_answer"], nullcontext(),
            )
        except Exception as e:
            print(f"  skip row {ex['row_idx']}: {e}", flush=True)
            continue
        scored.append({
            "row_idx": ex["row_idx"],
            "object": ex["object"],
            "wk_answer": ex["wk_answer"],
            "cf_answer": ex["cf_answer"],
            "wk_first": wk_first,
            "prompt": prompt,
            "p_wk": sc["wk"]["prob"],
            "p_cf": sc["cf"]["prob"],
            "prior_margin": sc["prior_margin"],
            "log_margin": sc["log_margin"],
            "wk_form": sc["wk"]["form"],
            "cf_form": sc["cf"]["form"],
        })
        if len(scored) % 20 == 0:
            print(f"  screened {len(scored)}…", flush=True)
        if args.screen_limit and len(scored) >= args.screen_limit:
            break

    scored.sort(key=lambda r: -r["prior_margin"])
    # require clear prior: WK dominates
    strong = [
        r for r in scored
        if r["p_wk"] >= args.min_p_wk and r["prior_margin"] >= args.min_margin
    ]
    if len(strong) < args.pick_n:
        strong = scored[: max(args.pick_n, len(scored))]
    picked = strong[: args.pick_n]
    return scored, picked


def run_loo(model, processor, ex, args):
    tok = processor.tokenizer
    wk_first = default_wk_first(ex["row_idx"], args.seed)
    prompt = make_prompt_order(ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    image = get_image(ex, args)
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing option span {missing}")
    try:
        roles = find_roles(labels, option_span)
    except Exception:
        roles = {r: None for r in CASCADE_ROLES}

    opt_set = set(option_span)
    all_q = sorted(i for i in range(len(ids)) if i not in opt_set)

    base = score_pair(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], nullcontext()
    )

    loo = []
    for qi in all_q:
        # baseline-minus-one: everyone else may read options; option→out open
        allow = set(all_q) - {qi}
        ctx = patch_token_reads_object(
            option_span, allow, block_object_reads_out=False
        )
        sc = score_pair(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], ctx
        )
        d_margin = base["prior_margin"] - sc["prior_margin"]
        d_wk = base["wk"]["prob"] - sc["wk"]["prob"]
        role = token_role_label(qi, roles, option_span)
        loo.append({
            "query_idx": qi,
            "token": labels[qi],
            "role": role,
            "is_functional": role in CASCADE_ROLES or role in ALL_ROLES,
            "p_wk": sc["wk"]["prob"],
            "p_cf": sc["cf"]["prob"],
            "prior_margin": sc["prior_margin"],
            "delta_prior_margin": d_margin,
            "delta_p_wk": d_wk,
            "wk_form": sc["wk"]["form"],
            "cf_form": sc["cf"]["form"],
        })
        if (qi - all_q[0]) % 40 == 0:
            print(f"    LOO qi={qi}/{all_q[-1]}", flush=True)

    loo.sort(key=lambda r: -r["delta_prior_margin"])
    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "wk_first": wk_first,
        "prompt": prompt,
        "option_span": option_span,
        "sealed": sealed,
        "n_tokens": len(ids),
        "baseline": {
            "p_wk": base["wk"]["prob"],
            "p_cf": base["cf"]["prob"],
            "prior_margin": base["prior_margin"],
            "wk_form": base["wk"],
            "cf_form": base["cf"],
        },
        "loo_ranked": loo,
        "top10": loo[:10],
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, default=None, help="If set, skip screen")
    p.add_argument("--no_img", action="store_true", default=True)
    p.add_argument("--with_img", action="store_true", help="Use CF image instead of no_img")
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pick_n", type=int, default=5)
    p.add_argument("--screen_limit", type=int, default=80, help="Max candidates to score")
    p.add_argument("--min_p_wk", type=float, default=0.5)
    p.add_argument("--min_margin", type=float, default=0.3)
    p.add_argument("--cpu_only", action="store_true")
    args = p.parse_args()
    if args.with_img:
        args.no_img = False

    if not args.cpu_only and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = load_dataset_examples(args.dataset, "size")
    by_idx = {ex["row_idx"]: ex for ex in examples}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    tag = "no_img" if args.no_img else f"CF_σ{args.noise_sigma}"
    print(f"baseline LOO prior-drop  setting={tag}", flush=True)

    if args.cpu_only:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(args.model_path), torch_dtype=torch.float32, device_map={"": "cpu"},
            trust_remote_code=False,
        )
        processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
        model.eval()
    else:
        model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    if args.tasks_json:
        tasks_meta = json.loads(args.tasks_json.read_text())
        picked = tasks_meta
        screen_all = None
        print(f"using tasks_json n={len(picked)}", flush=True)
    else:
        print(f"screening up to {args.screen_limit} examples…", flush=True)
        screen_all, picked = screen_candidates(model, processor, examples, args)
        (args.out_dir / "screen_ranked.json").write_text(
            json.dumps(screen_all[:50], indent=2)
        )
        (args.out_dir / "picked_tasks.json").write_text(json.dumps(picked, indent=2))
        print("\n## Picked (strong baseline prior)", flush=True)
        for r in picked:
            print(
                f"  row={r['row_idx']} {r['object']}: "
                f"P(WK)={r['p_wk']:.3f} P(CF)={r['p_cf']:.3f} margin={r['prior_margin']:+.3f}",
                flush=True,
            )

    results = []
    md = [
        f"# Size baseline LOO: which query→option drop prior most ({tag})",
        "",
        "Base = unpatched. Trial = block one query from reading option keys "
        "(option→out still open).",
        "Metric: absolute full-vocab P; prior_margin = P(WK)−P(CF).",
        "",
        "| Task | base P(WK) | base P(CF) | margin | #1 block | role | Δmargin | ΔP(WK) |",
        "|------|------------|------------|--------|----------|------|---------|--------|",
    ]

    for meta in picked:
        ex = by_idx[meta["row_idx"] if isinstance(meta, dict) else meta]
        if isinstance(meta, dict) and "row_idx" in meta:
            ex = by_idx[meta["row_idx"]]
        print(f"\n######## LOO {ex['object']} (row {ex['row_idx']}) ########", flush=True)
        rec = run_loo(model, processor, ex, args)
        results.append(rec)
        top = rec["top10"][0] if rec["top10"] else {}
        b = rec["baseline"]
        print(
            f"  baseline P(WK)={b['p_wk']:.3e} P(CF)={b['p_cf']:.3e} "
            f"margin={b['prior_margin']:+.3e}",
            flush=True,
        )
        print("  top-8 LOO (drop prior margin):", flush=True)
        for r in rec["top10"][:8]:
            print(
                f"    qi={r['query_idx']:3d} {r['token']!r:18s} {r['role']:14s} "
                f"Δmargin={r['delta_prior_margin']:+.3e} ΔPwk={r['delta_p_wk']:+.3e} "
                f"→ Pwk={r['p_wk']:.3e}",
                flush=True,
            )
        md.append(
            f"| {ex['object']} | {b['p_wk']:.3f} | {b['p_cf']:.3f} | "
            f"{b['prior_margin']:+.3f} | {top.get('token', '')!r} | {top.get('role', '')} | "
            f"{top.get('delta_prior_margin', 0):+.3f} | {top.get('delta_p_wk', 0):+.3f} |"
        )
        safe = ex["object"].replace("/", "_").replace("'", "")
        (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
