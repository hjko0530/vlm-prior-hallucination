#!/usr/bin/env python3
"""Size MCQ: options blinded + greedy token knockout on CF high-noise.

Setup
-----
  Prompt: size split (Which ... bigger, A or B?)
  Seal span = BOTH option names (wk_answer + cf_answer token positions).
  options_blind (iso): no query may read option keys; option tokens cannot read out.
  all_open: every other query may read option keys.

On CF image + pixel noise σ=320:
  1) Leave-one-out: block one query from reading options; rank by ΔP(WK).
  2) Greedy knockout: cumulatively block queries (worst-first marginal drop)
     until P(WK) falls below --recover_thresh (default 0.5) or gains vanish.

Metric: first-token P2(WK) vs P(CF) on wk_answer / cf_answer.
"""
from __future__ import annotations

import json
import os
import sys
import time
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
from run_visual_counterfact_easy_imstart_head_knockout import score_p_wk_from_lp  # noqa: E402
from run_visual_counterfact_functional_cascade_knockout import CASCADE_ROLES  # noqa: E402
from run_visual_counterfact_isolate_vc_family_clear_high import (  # noqa: E402
    resolve_seal_span,
)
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
from run_visual_counterfact_prior_leak_token_addback import (  # noqa: E402
    patch_token_reads_object,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_option_blind_ko"
)


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def token_role_label(qi: int, roles: dict, span: list[int]) -> str:
    obj_end = max(span)
    for name in ALL_ROLES:
        if roles.get(name) == qi:
            return name
    if qi < min(span):
        return "left_context"
    if qi <= obj_end:
        return "option_span"
    return "content_right"


@torch.no_grad()
def score_allowed(
    model, processor, prompt, image, wk_answers, cf_answer, option_span, allowed
):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    ctx = patch_token_reads_object(option_span, allowed)
    with ctx:
        out = model(**inputs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    sc = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out, inputs
    return sc


def greedy_knockout(
    model,
    processor,
    prompt,
    image,
    ex,
    option_span,
    all_q: set[int],
    labels: list[str],
    roles: dict,
    *,
    base_p: float,
    recover_thresh: float,
    min_drop: float,
    max_steps: int,
):
    """Block queries from reading options; pick max marginal drop each step."""
    allowed = set(all_q)
    blocked: list[dict] = []
    cache: dict[frozenset, float] = {}

    def pwk(allow: set[int]) -> float:
        key = frozenset(allow)
        if key not in cache:
            cache[key] = score_allowed(
                model, processor, prompt, image,
                ex["wk_answers"], ex["cf_answer"], option_span, allow,
            )["p2_wk"]
        return cache[key]

    steps = []
    step0 = {
        "step": 0,
        "blocked_qi": None,
        "blocked_token": None,
        "role": None,
        "n_blocked": 0,
        "p2_wk": base_p,
        "delta_step": 0.0,
        "recovered_below_thresh": base_p < recover_thresh,
    }
    steps.append(step0)

    cur_p = base_p
    for step in range(1, max_steps + 1):
        if not allowed:
            break
        best_qi, best_p, best_drop = None, None, None
        for qi in sorted(allowed):
            trial = allowed - {qi}
            p = pwk(trial)
            drop = cur_p - p
            if best_drop is None or drop > best_drop:
                best_qi, best_p, best_drop = qi, p, drop
        if best_qi is None or best_drop is None or best_drop < min_drop:
            break
        allowed.remove(best_qi)
        entry = {
            "step": step,
            "blocked_qi": best_qi,
            "blocked_token": labels[best_qi],
            "role": token_role_label(best_qi, roles, option_span),
            "n_blocked": step,
            "p2_wk": best_p,
            "delta_step": -best_drop,
            "marginal_drop": best_drop,
            "delta_vs_base": base_p - best_p,
        }
        steps.append(entry)
        blocked.append(entry)
        cur_p = best_p
        if cur_p < recover_thresh:
            entry["recovered_below_thresh"] = True
            break
    else:
        if steps:
            steps[-1]["recovered_below_thresh"] = steps[-1]["p2_wk"] < recover_thresh

    recover = next((s for s in steps if s.get("recovered_below_thresh")), None)
    return {
        "trajectory": steps,
        "recover_step": recover,
        "final_p2_wk": cur_p,
        "n_blocked": max(0, len(steps) - 1),
    }


def run_task(model, processor, ex, seed_base: int, args):
    tok = processor.tokenizer
    prompt = make_prompt(
        "size", ex["object"], ex["wk_answer"], ex["cf_answer"],
        ex["row_idx"], args.seed,
    )
    cf0 = decode_image(ex["counterfact_image"])
    _, cf0 = resize_pair(cf0, cf0.copy(), args.max_side)
    image = add_pixel_gauss(cf0, args.noise_sigma, seed_base)

    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    labels = [tok.decode([i]) for i in ids]
    option_span, sealed, missing = resolve_seal_span(tok, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing option span {missing} for row {ex['row_idx']}")
    try:
        roles = find_roles(labels, option_span)
    except Exception:
        roles = {r: None for r in CASCADE_ROLES}

    opt_set = set(option_span)
    all_q = {i for i in range(len(ids)) if i not in opt_set}

    baseline = score_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        option_span, None,
    )
    blind = score_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        option_span, set(),
    )
    all_open = score_allowed(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
        option_span, all_q,
    )
    room = all_open["p2_wk"] - blind["p2_wk"]

    # leave-one-out block
    loo_rows = []
    for qi in sorted(all_q):
        sc = score_allowed(
            model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"],
            option_span, all_q - {qi},
        )
        drop = all_open["p2_wk"] - sc["p2_wk"]
        role = token_role_label(qi, roles, option_span)
        loo_rows.append({
            "query_idx": qi,
            "token": labels[qi],
            "role": role,
            "is_functional": role in CASCADE_ROLES,
            "p2_wk": sc["p2_wk"],
            "delta_vs_all_open": drop,
            "frac_of_room": drop / room if room > 1e-6 else None,
        })
    loo_rows.sort(key=lambda r: -r["delta_vs_all_open"])

    greedy = greedy_knockout(
        model, processor, prompt, image, ex, option_span, all_q, labels, roles,
        base_p=all_open["p2_wk"],
        recover_thresh=args.recover_thresh,
        min_drop=args.min_drop,
        max_steps=args.max_steps,
    )
    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "prompt": prompt,
        "sealed_names": sealed,
        "option_span": option_span,
        "n_tokens": len(ids),
        "baseline": baseline,
        "options_blind": blind,
        "all_open": all_open,
        "room": room,
        "loo_ranked": loo_rows,
        "greedy_ko": greedy,
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recover_thresh", type=float, default=0.5)
    p.add_argument("--min_drop", type=float, default=0.01)
    p.add_argument("--max_steps", type=int, default=40)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    tasks = []
    for t in json.loads(args.tasks_json.read_text()):
        ex = examples[t["row_idx"]]
        tasks.append(ex)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print(f"size option-blind greedy KO  n={len(tasks)} σ={args.noise_sigma}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for ex in tasks:
            seed = stable_seed(ex["row_idx"], "size_opt_blind_ko", args.noise_sigma)
            rec = run_task(model, processor, ex, seed, args)
            summaries.append(rec)

            print(f"\n######## {ex['object']} ({ex['wk_answer']} vs {ex['cf_answer']}) ########", flush=True)
            print(
                f"  baseline={rec['baseline']['p2_wk']:.3f} "
                f"blind={rec['options_blind']['p2_wk']:.3f} "
                f"all_open={rec['all_open']['p2_wk']:.3f} room={rec['room']:.3f}",
                flush=True,
            )
            print("  top-10 LOO block:", flush=True)
            for r in rec["loo_ranked"][:10]:
                print(
                    f"    qi={r['query_idx']:3d} {r['token']!r:18s} {r['role']:16s} "
                    f"Δ={r['delta_vs_all_open']:+.3f}",
                    flush=True,
                )
            g = rec["greedy_ko"]
            rec_step = g.get("recover_step")
            if rec_step and rec_step.get("step", 0) > 0:
                print(
                    f"  GREEDY P(WK)<{args.recover_thresh} at step {rec_step['step']}: "
                    f"-{rec_step['blocked_token']!r} ({rec_step.get('role')}) "
                    f"P={rec_step['p2_wk']:.3f}",
                    flush=True,
                )
            else:
                print(f"  GREEDY final P={g['final_p2_wk']:.3f} (not below {args.recover_thresh})", flush=True)
            for s in g["trajectory"][:5]:
                if s["step"] == 0:
                    continue
                print(
                    f"    step {s['step']:2d} block {s['blocked_token']!r:16s} "
                    f"P={s['p2_wk']:.3f} Δstep={s['delta_step']:+.3f}",
                    flush=True,
                )
            if len(g["trajectory"]) > 6:
                for s in g["trajectory"][-3:]:
                    if s["step"] == 0:
                        continue
                    print(
                        f"    step {s['step']:2d} block {s.get('blocked_token',''):16} "
                        f"P={s['p2_wk']:.3f}",
                        flush=True,
                    )

            fout.write(json.dumps({"phase": "task", **rec}, default=str) + "\n")
            safe = ex["object"].replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(json.dumps(rec, indent=2))

    lines = [
        "# Size: options blind + greedy token KO (CF noise)",
        "",
        f"σ={args.noise_sigma}. Seal span = both option names. "
        f"blind=iso (no read options); all_open=all other queries read options.",
        "",
        "## Summary",
        "",
        "| Task | WK vs CF | baseline | blind | all_open | #1 LOO | Δ | greedy step<P0.5 |",
        "|------|----------|----------|-------|----------|--------|---|------------------|",
    ]
    for rec in summaries:
        b1 = rec["loo_ranked"][0] if rec["loo_ranked"] else {}
        rs = rec["greedy_ko"].get("recover_step")
        rs_s = (
            f"step {rs['step']} {rs.get('blocked_token','')!r}"
            if rs and rs.get("step", 0) > 0
            else f"final {rec['greedy_ko']['final_p2_wk']:.2f}"
        )
        lines.append(
            f"| {rec['object']} | {rec['wk_answer']} vs {rec['cf_answer']} | "
            f"{rec['baseline']['p2_wk']:.2f} | {rec['options_blind']['p2_wk']:.2f} | "
            f"{rec['all_open']['p2_wk']:.2f} | {b1.get('token','')} | "
            f"{b1.get('delta_vs_all_open', 0):+.2f} | {rs_s} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, default=str))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
