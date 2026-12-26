#!/usr/bin/env python3
"""Gordon setter Tier-2 add-back: enumerate all pairs among non-Tier1 peak heads.

Base: peak layers all blocked except the opened pair.
Tier1 (frac>5% singles) excluded from search: L0H23/24/25/26.
Report pairs with frac_of_peak_room > threshold.
Also verify: open all Tier2-critical heads together; remainder full-open check.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)
from run_visual_counterfact_prior_leak_token_addback import (  # noqa: E402
    find_token_span,
    make_prompt,
)
from run_visual_counterfact_outside_open_block_object_internal import (  # noqa: E402
    patch_object_internal_control,
    run_score,
)
from run_visual_counterfact_object_internal_head_addback import (  # noqa: E402
    peak_blocked_heads,
    pick_layers_for_task,
)

OUT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_object_internal_tier2_gordon"
)

TIER1 = {(0, 23), (0, 24), (0, 25), (0, 26)}
FRAC_THRESH = 0.05


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac_thresh", type=float, default=FRAC_THRESH)
    p.add_argument("--out_dir", type=Path, default=OUT)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    cum_path = (
        HERE
        / "unclear_experiments_qwen2.5/object_prior_attn_path/results"
        / "visual_counterfact_object_internal_cumulative_layer_open/summary.json"
    )
    tasks_path = (
        HERE
        / "unclear_experiments_qwen2.5/object_prior_attn_path/results"
        / "visual_counterfact_object_reads_out_n58_dist/phase2_easy_tasks.json"
    )
    cum = {t["object"]: t for t in json.loads(cum_path.read_text())}
    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(DEFAULT_DATASET, "color")}
    spec = next(t for t in json.loads(tasks_path.read_text()) if t["object"] == "Gordon setter")
    ex = examples[spec["row_idx"]]
    obj = ex["object"]
    peak_layers = pick_layers_for_task(cum[obj], 4)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(DEFAULT_MODEL)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = int(cfg.num_attention_heads)

    pool = peak_blocked_heads(peak_layers, nH)
    remaining = sorted(pool - TIER1)
    prompt = make_prompt(obj)
    ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][0].tolist()
    span = find_token_span(processor.tokenizer, ids, obj)

    def score_opened(opened: set[tuple[int, int]]) -> float:
        blocked = pool - opened
        ctx = patch_object_internal_control(
            span, internal_layers=None, blocked_internal_heads=blocked
        )
        return run_score(model, processor, prompt, ex["wk_answers"], ex["cf_answer"], ctx)[
            "p2_wk"
        ]

    print(f"Gordon setter Tier2 peak={peak_layers} pool={len(pool)} remaining={len(remaining)}")
    print(f"Tier1 excluded: {sorted(TIER1)}  thresh={args.frac_thresh}", flush=True)

    peak_blocked = score_opened(set())
    full = score_opened(pool)
    peak_room = full - peak_blocked
    print(
        f"peak_blocked={peak_blocked:.4f} full={full:.4f} room={peak_room:+.4f}",
        flush=True,
    )

    n_pairs = len(remaining) * (len(remaining) - 1) // 2
    print(f"scanning C({len(remaining)},2)={n_pairs} pairs...", flush=True)
    t0 = time.time()
    strong = []
    all_rows = []
    done = 0
    with (args.out_dir / "pair_scores.jsonl").open("w") as fout:
        for a, b in itertools.combinations(remaining, 2):
            opened = {a, b}
            p = score_opened(opened)
            d = p - peak_blocked
            frac = d / peak_room if peak_room > 1e-6 else 0.0
            row = {
                "a": list(a),
                "b": list(b),
                "p2_wk": p,
                "delta": d,
                "frac_of_peak_room": frac,
            }
            fout.write(json.dumps(row) + "\n")
            all_rows.append(row)
            if frac > args.frac_thresh:
                strong.append(row)
            done += 1
            if done % 500 == 0 or done == n_pairs:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (n_pairs - done) / rate if rate > 0 else 0
                print(
                    f"  {done}/{n_pairs} ({100*done/n_pairs:.0f}%) "
                    f"strong={len(strong)} {elapsed:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    strong.sort(key=lambda r: -r["frac_of_peak_room"])
    print(f"\nTier2 strong pairs (frac>{args.frac_thresh}): {len(strong)}", flush=True)
    for r in strong[:30]:
        a, b = r["a"], r["b"]
        print(
            f"  L{a[0]}H{a[1]}+L{b[0]}H{b[1]}  P={r['p2_wk']:.3f} frac={r['frac_of_peak_room']:.3f}",
            flush=True,
        )
    if len(strong) > 30:
        print(f"  ... +{len(strong)-30} more", flush=True)

    # heads appearing in any strong pair
    critical_heads = set()
    for r in strong:
        critical_heads.add(tuple(r["a"]))
        critical_heads.add(tuple(r["b"]))

    # remainder = remaining - critical_heads (after removing heads that appear in strong pairs)
    rem_after = set(remaining) - critical_heads
    print(f"\nheads in ≥1 strong pair: {len(critical_heads)}", flush=True)
    print(f"remainder after removing those: {len(rem_after)}", flush=True)

    checks = {
        "open_all_strong_pair_heads": score_opened(critical_heads) if critical_heads else peak_blocked,
        "open_remainder_only": score_opened(rem_after) if rem_after else peak_blocked,
        "block_critical_open_rest_peak": score_opened(pool - critical_heads - TIER1)
        if critical_heads
        else full,
        "block_tier1_and_critical": score_opened(pool - critical_heads - TIER1)
        if True
        else None,
    }
    # also: full open except block tier1+all heads that appear in strong pairs
    block_set = TIER1 | critical_heads
    checks["full_open_block_tier1_and_critical"] = score_opened(pool - block_set)

    print("\n=== verification ===", flush=True)
    for name, p in checks.items():
        frac = (p - peak_blocked) / peak_room if peak_room > 1e-6 else 0
        print(f"  {name:40s} P={p:.4f} frac_room={frac:.3f}", flush=True)

    summary = {
        "object": obj,
        "peak_layers": peak_layers,
        "tier1": [list(h) for h in sorted(TIER1)],
        "frac_thresh": args.frac_thresh,
        "peak_blocked_p2_wk": peak_blocked,
        "full_p2_wk": full,
        "peak_room": peak_room,
        "n_remaining": len(remaining),
        "n_pairs_scanned": n_pairs,
        "n_strong_pairs": len(strong),
        "top_strong_pairs": strong[:50],
        "critical_heads_in_strong_pairs": [list(h) for h in sorted(critical_heads)],
        "n_critical_heads": len(critical_heads),
        "n_remainder": len(rem_after),
        "checks": checks,
        "elapsed_s": time.time() - t0,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
