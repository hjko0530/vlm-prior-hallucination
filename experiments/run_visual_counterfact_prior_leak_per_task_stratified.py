#!/usr/bin/env python3
"""Per-task prior-leak scan: stratified objects × single-head + single-layer.

Hypothesis: which layer/head restores P(WK) after object isolation is
task-specific (fruit color vs animal color need not share heads).

For each task separately (no cross-task pooling of rankings):
  1) baseline + full isolate refs
  2) open each layer (outside→object, all heads)
  3) open each head alone
Then write per-task rankings and cross-task top-k overlap (Jaccard).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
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
from run_visual_counterfact_prior_leak_head_addback import score_p_wk  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_leak_per_task_stratified"
)

# Stratified: fruit / animal / tool / plant / artifact (disjoint from prior 5)
DEFAULT_TASKS = [
    {"category": "fruit", "row_idx": 49, "object": "banana"},
    {"category": "animal", "row_idx": 168, "object": "elephant"},
    {"category": "tool", "row_idx": 250, "object": "knife"},
    {"category": "plant", "row_idx": 86, "object": "broccoli"},
    {"category": "artifact", "row_idx": 429, "object": "taxi"},
]


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--sigma_pure", type=float, default=480.0)
    p.add_argument("--settings", nargs="+", default=["no_img", "gauss480"])
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--skip_heads", action="store_true")
    p.add_argument("--skip_layers", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = []
    for t in DEFAULT_TASKS:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"], (ex["object"], t["object"])
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "category": t["category"],
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "settings": args.settings,
                "top_k": args.top_k,
                "protocol": (
                    "per-task: from isolate, open outside→object on one layer "
                    "or one head; object→outside always blocked; rankings not pooled"
                ),
            },
            indent=2,
        )
    )

    print(
        f"per-task stratified scan n={len(tasks)} "
        f"objects={[t['object'] for t in tasks]} settings={args.settings}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = int(cfg.num_attention_heads)
    print(f"nL={nL} nH={nH}", flush=True)

    packed = []
    for t in tasks:
        ex = t["ex"]
        prompt = make_prompt(
            "color",
            ex["object"],
            ex["wk_answer"],
            ex["cf_answer"],
            ex["row_idx"],
            args.seed,
        )
        wk_img = decode_image(ex["original_image"])
        cf_img = decode_image(ex["counterfact_image"])
        wk_img, _ = resize_pair(wk_img, cf_img, args.max_side)
        gauss = pure_gauss_image(
            wk_img.size,
            sigma=args.sigma_pure,
            seed=stable_seed(ex["row_idx"], "gauss480"),
        )
        entry = {
            "category": t["category"],
            "ex": ex,
            "prompt": prompt,
            "images": {"no_img": None, "gauss480": gauss},
            "spans": {},
        }
        for setting in args.settings:
            ids = build_chat_inputs(
                model, processor, prompt, entry["images"][setting], answer=None
            )["input_ids"][0].tolist()
            span = find_token_span(tok, ids, ex["object"])
            if not span:
                raise RuntimeError(f"span missing {ex['object']} {setting}")
            entry["spans"][setting] = span
        packed.append(entry)

    def score(entry, setting, mode, allowed=None):
        return score_p_wk(
            model,
            processor,
            entry["images"][setting],
            entry["prompt"],
            entry["ex"]["wk_answers"],
            entry["ex"]["cf_answer"],
            entry["spans"][setting],
            allowed if allowed is not None else set(),
            mode=mode,
        )

    t0 = time.time()
    per_task: dict = {}
    jsonl = args.out_dir / "pair_results.jsonl"

    with jsonl.open("w") as fout:
        for entry in packed:
            rid = entry["ex"]["row_idx"]
            obj = entry["ex"]["object"]
            cat = entry["category"]
            print(f"\n######## TASK {cat}/{obj} ########", flush=True)

            refs = {}
            for setting in args.settings:
                b = score(entry, setting, "baseline")
                iso = score(entry, setting, "isolate", set())
                refs[setting] = {"baseline": b["p2_wk"], "isolate": iso["p2_wk"]}
                for tag, sc in (("baseline", b), ("isolate", iso)):
                    fout.write(
                        json.dumps(
                            {
                                "phase": "ref",
                                "category": cat,
                                "object": obj,
                                "row_idx": rid,
                                "setting": setting,
                                "config": tag,
                                "p2_wk": sc["p2_wk"],
                            }
                        )
                        + "\n"
                    )
                print(
                    f"  REF {setting:8s} base={b['p2_wk']:.3f} iso={iso['p2_wk']:.3f} "
                    f"drop={b['p2_wk']-iso['p2_wk']:+.3f}",
                    flush=True,
                )

            layer_rows = []
            if not args.skip_layers:
                print("  --- layers ---", flush=True)
                for L in range(nL):
                    allowed = {(L, h) for h in range(nH)}
                    deltas = []
                    by_set = {}
                    for setting in args.settings:
                        sc = score(entry, setting, "allowlist", allowed)
                        d = sc["p2_wk"] - refs[setting]["isolate"]
                        by_set[setting] = d
                        deltas.append(d)
                        fout.write(
                            json.dumps(
                                {
                                    "phase": "layer",
                                    "category": cat,
                                    "object": obj,
                                    "row_idx": rid,
                                    "setting": setting,
                                    "layer": L,
                                    "p2_wk": sc["p2_wk"],
                                    "delta_vs_isolate": d,
                                }
                            )
                            + "\n"
                        )
                    layer_rows.append(
                        {
                            "layer": L,
                            "mean_delta": float(np.mean(deltas)),
                            "delta_by_setting": by_set,
                        }
                    )
                    if L % 7 == 0 or abs(float(np.mean(deltas))) >= 0.02:
                        print(
                            f"    L{L:02d} Δ={float(np.mean(deltas)):+.3f} "
                            f"t={time.time()-t0:.0f}s",
                            flush=True,
                        )
                layer_rows.sort(key=lambda x: -x["mean_delta"])

            head_rows = []
            if not args.skip_heads:
                print("  --- heads ---", flush=True)
                for L in range(nL):
                    for h in range(nH):
                        allowed = {(L, h)}
                        deltas = []
                        by_set = {}
                        for setting in args.settings:
                            sc = score(entry, setting, "allowlist", allowed)
                            d = sc["p2_wk"] - refs[setting]["isolate"]
                            by_set[setting] = d
                            deltas.append(d)
                            fout.write(
                                json.dumps(
                                    {
                                        "phase": "head",
                                        "category": cat,
                                        "object": obj,
                                        "row_idx": rid,
                                        "setting": setting,
                                        "head": f"L{L}H{h}",
                                        "layer": L,
                                        "head_idx": h,
                                        "p2_wk": sc["p2_wk"],
                                        "delta_vs_isolate": d,
                                    }
                                )
                                + "\n"
                            )
                        mean_d = float(np.mean(deltas))
                        head_rows.append(
                            {
                                "head": f"L{L}H{h}",
                                "layer": L,
                                "head_idx": h,
                                "mean_delta": mean_d,
                                "delta_by_setting": by_set,
                            }
                        )
                    print(
                        f"    done layer {L:02d}/27 best_so_far="
                        f"{max(head_rows, key=lambda x: x['mean_delta'])['head']} "
                        f"Δ={max(r['mean_delta'] for r in head_rows):+.3f} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                head_rows.sort(key=lambda x: -x["mean_delta"])

            task_out = {
                "category": cat,
                "object": obj,
                "row_idx": rid,
                "refs": refs,
                "mean_drop": float(
                    np.mean(
                        [refs[s]["baseline"] - refs[s]["isolate"] for s in args.settings]
                    )
                ),
                "top_layers": layer_rows[: args.top_k],
                "top_heads": head_rows[: args.top_k],
                "all_layers": layer_rows,
                "all_heads": head_rows,
            }
            per_task[obj] = task_out
            (args.out_dir / f"task_{cat}_{obj.replace(' ', '_')}.json").write_text(
                json.dumps(
                    {
                        **{k: v for k, v in task_out.items() if k not in ("all_heads", "all_layers")},
                        "all_layers": layer_rows,
                        # keep full head ranking but it can be large — store ranked file separately
                    },
                    indent=2,
                )
            )
            (args.out_dir / f"task_{cat}_{obj.replace(' ', '_')}_heads_ranked.json").write_text(
                json.dumps(head_rows, indent=2)
            )
            print(
                f"  BEST layer=L{layer_rows[0]['layer'] if layer_rows else -1} "
                f"Δ={layer_rows[0]['mean_delta']:+.3f}" if layer_rows else "  no layers",
                flush=True,
            )
            if head_rows:
                print(
                    f"  BEST head={head_rows[0]['head']} Δ={head_rows[0]['mean_delta']:+.3f}",
                    flush=True,
                )
                print(
                    "  top10: "
                    + ", ".join(
                        f"{x['head']}({x['mean_delta']:+.3f})" for x in head_rows[:10]
                    ),
                    flush=True,
                )

    # overlap
    objs = [t["object"] for t in tasks]
    k = args.top_k
    head_sets = {
        o: {x["head"] for x in per_task[o]["top_heads"][:k]} for o in objs
    }
    layer_sets = {
        o: {x["layer"] for x in per_task[o]["top_layers"][:k]} for o in objs
    }
    head_jac = {}
    layer_jac = {}
    for i, o1 in enumerate(objs):
        for o2 in objs[i:]:
            head_jac[f"{o1}||{o2}"] = jaccard(head_sets[o1], head_sets[o2])
            layer_jac[f"{o1}||{o2}"] = jaccard(layer_sets[o1], layer_sets[o2])

    # best head uniqueness
    best_heads = {o: per_task[o]["top_heads"][0]["head"] if per_task[o]["top_heads"] else None for o in objs}
    best_layers = {
        o: per_task[o]["top_layers"][0]["layer"] if per_task[o]["top_layers"] else None
        for o in objs
    }

    summary = {
        "tasks": [
            {
                "category": per_task[o]["category"],
                "object": o,
                "mean_drop": per_task[o]["mean_drop"],
                "best_head": best_heads[o],
                "best_head_delta": per_task[o]["top_heads"][0]["mean_delta"]
                if per_task[o]["top_heads"]
                else None,
                "best_layer": best_layers[o],
                "best_layer_delta": per_task[o]["top_layers"][0]["mean_delta"]
                if per_task[o]["top_layers"]
                else None,
                "top_heads": per_task[o]["top_heads"][:k],
                "top_layers": per_task[o]["top_layers"][:k],
            }
            for o in objs
        ],
        "jaccard_top_heads": head_jac,
        "jaccard_top_layers": layer_jac,
        "n_unique_best_heads": len(set(best_heads.values())),
        "n_unique_best_layers": len(set(best_layers.values())),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "overlap.json").write_text(
        json.dumps(
            {
                "top_k": k,
                "head_sets": {o: sorted(head_sets[o]) for o in objs},
                "layer_sets": {o: sorted(layer_sets[o]) for o in objs},
                "jaccard_heads": head_jac,
                "jaccard_layers": layer_jac,
                "best_heads": best_heads,
                "best_layers": best_layers,
            },
            indent=2,
        )
    )

    print("\n=== SUMMARY ===", flush=True)
    for t in summary["tasks"]:
        print(
            f"  {t['category']:8s} {t['object']:12s} drop={t['mean_drop']:.3f} "
            f"bestH={t['best_head']}({t['best_head_delta']:+.3f}) "
            f"bestL=L{t['best_layer']}({t['best_layer_delta']:+.3f})",
            flush=True,
        )
    print(f"unique best heads: {summary['n_unique_best_heads']}/5", flush=True)
    print(f"unique best layers: {summary['n_unique_best_layers']}/5", flush=True)
    print("head Jaccard (off-diag):", flush=True)
    for key, v in head_jac.items():
        a, b = key.split("||")
        if a != b:
            print(f"  {a} vs {b}: {v:.2f}", flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
