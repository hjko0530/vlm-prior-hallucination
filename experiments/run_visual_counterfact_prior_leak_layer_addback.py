#!/usr/bin/env python3
"""Layer add-back from full object isolation — restore prior.

Companion to head add-back. Protocol (same 5 high-signal VC color tasks):
  1) Refs: baseline, full bidirectional isolate
  2) Single-layer open: isolate all, but allow outside→object on ALL heads
     in one layer (object→outside stays blocked everywhere)
  3) Greedy layer combo: iteratively add the layer that most raises mean P(WK)
     vs isolate; early-stop on tiny step gains
  4) Open top pool layers together as a bundle

Goal: which layers, alone and together, restore world-prior (P(WK)) the most.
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
from run_visual_counterfact_prior_leak_head_addback import (  # noqa: E402
    DEFAULT_TASKS,
    score_p_wk,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_leak_layer_addback"
)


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
    p.add_argument("--pool_thresh", type=float, default=0.005)
    p.add_argument("--pool_top_k", type=int, default=12)
    p.add_argument("--greedy_max_steps", type=int, default=10)
    p.add_argument("--greedy_min_step", type=float, default=0.005)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = [examples[t["row_idx"]] for t in DEFAULT_TASKS]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "wk": ex["wk_answer"],
                        "cf": ex["cf_answer"],
                    }
                    for ex in tasks
                ],
                "settings": args.settings,
                "protocol": (
                    "from full isolate, open outside→object on whole layers; "
                    "object→outside always blocked; greedy layer combo"
                ),
                "pool_thresh": args.pool_thresh,
                "pool_top_k": args.pool_top_k,
                "greedy_max_steps": args.greedy_max_steps,
                "greedy_min_step": args.greedy_min_step,
            },
            indent=2,
        )
    )

    print(
        f"prior-leak LAYER add-back n_tasks={len(tasks)} settings={args.settings}",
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
    for ex in tasks:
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

    iso_map: dict[tuple[int, str], float] = {}
    base_map: dict[tuple[int, str], float] = {}
    t0 = time.time()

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

    def eval_layers(layer_set: set[int]):
        allowed = {(L, h) for L in layer_set for h in range(nH)}
        rows = []
        for entry in packed:
            rid = entry["ex"]["row_idx"]
            for setting in args.settings:
                if not layer_set:
                    sc = score(entry, setting, "isolate", set())
                else:
                    sc = score(entry, setting, "allowlist", allowed)
                iso_p = iso_map[(rid, setting)]
                rows.append(
                    {
                        "row_idx": rid,
                        "object": entry["ex"]["object"],
                        "setting": setting,
                        "layers": sorted(layer_set),
                        "p2_wk": sc["p2_wk"],
                        "delta_vs_isolate": sc["p2_wk"] - iso_p,
                        "delta_vs_baseline": sc["p2_wk"] - base_map[(rid, setting)],
                    }
                )
        mean_p = float(np.mean([r["p2_wk"] for r in rows]))
        mean_d = float(np.mean([r["delta_vs_isolate"] for r in rows]))
        by_set = defaultdict(list)
        for r in rows:
            by_set[r["setting"]].append(r["delta_vs_isolate"])
        mean_by = {s: float(np.mean(by_set[s])) for s in args.settings}
        return mean_p, mean_d, mean_by, rows

    summary: dict = {"refs": {}, "single_layer": [], "greedy": []}
    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        print("\n=== REFS ===", flush=True)
        for entry in packed:
            rid = entry["ex"]["row_idx"]
            for setting in args.settings:
                b = score(entry, setting, "baseline")
                iso = score(entry, setting, "isolate", set())
                base_map[(rid, setting)] = b["p2_wk"]
                iso_map[(rid, setting)] = iso["p2_wk"]
                for tag, sc in (("baseline", b), ("isolate", iso)):
                    fout.write(
                        json.dumps(
                            {
                                "phase": "ref",
                                "config": tag,
                                "row_idx": rid,
                                "object": entry["ex"]["object"],
                                "setting": setting,
                                "p2_wk": sc["p2_wk"],
                            }
                        )
                        + "\n"
                    )
                print(
                    f"  {entry['ex']['object'][:22]:22s} {setting:8s} "
                    f"base={b['p2_wk']:.3f} iso={iso['p2_wk']:.3f} "
                    f"drop={b['p2_wk']-iso['p2_wk']:+.3f}",
                    flush=True,
                )
        base_p = float(np.mean(list(base_map.values())))
        iso_p = float(np.mean(list(iso_map.values())))
        summary["refs"] = {
            "baseline_mean_p2_wk": base_p,
            "isolate_mean_p2_wk": iso_p,
            "drop": base_p - iso_p,
        }
        print(
            f"  MEAN base={base_p:.3f} iso={iso_p:.3f} drop={base_p-iso_p:+.3f}",
            flush=True,
        )

        print("\n=== SINGLE LAYER OPEN ===", flush=True)
        single = []
        for L in range(nL):
            mean_p, mean_d, mean_by, rows = eval_layers({L})
            for r in rows:
                fout.write(json.dumps({"phase": "single", "layer": L, **r}) + "\n")
            rec = {
                "layer": L,
                "mean_p2_wk": mean_p,
                "mean_delta_vs_isolate": mean_d,
                "mean_by_setting": mean_by,
                "gap_to_baseline": mean_p - base_p,
            }
            single.append(rec)
            print(
                f"  L{L:02d} P={mean_p:.3f} ΔvsIso={mean_d:+.3f} "
                f"by={ {k: round(v, 3) for k, v in mean_by.items()} } "
                f"t={time.time()-t0:.0f}s",
                flush=True,
            )
        single.sort(key=lambda x: -x["mean_delta_vs_isolate"])
        summary["single_layer"] = single
        (args.out_dir / "single_layer_ranked.json").write_text(
            json.dumps(single, indent=2)
        )
        print("\nTop layers by prior restore:", flush=True)
        for x in single[:10]:
            print(
                f"  L{x['layer']:02d} Δ={x['mean_delta_vs_isolate']:+.3f} "
                f"P={x['mean_p2_wk']:.3f}",
                flush=True,
            )

        print("\n=== GREEDY LAYER COMBO ===", flush=True)
        pool = [x for x in single if x["mean_delta_vs_isolate"] >= args.pool_thresh]
        if len(pool) < 2:
            pool = single[: args.pool_top_k]
        else:
            pool = pool[: args.pool_top_k]
        pool_Ls = [x["layer"] for x in pool]
        print(f"  pool={['L' + str(L) for L in pool_Ls]}", flush=True)

        cache: dict[frozenset, tuple] = {
            frozenset(): (iso_p, 0.0, {}, []),
        }
        for x in single:
            cache[frozenset([x["layer"]])] = (
                x["mean_p2_wk"],
                x["mean_delta_vs_isolate"],
                x["mean_by_setting"],
                [],
            )

        chosen: set[int] = set()
        remaining = set(pool_Ls)
        cur_d = 0.0
        greedy = []
        for step in range(1, args.greedy_max_steps + 1):
            if not remaining:
                break
            best_L, best_pack = None, None
            for L in sorted(remaining):
                key = frozenset(chosen | {L})
                if key not in cache:
                    mean_p, mean_d, mean_by, rows = eval_layers(set(key))
                    for r in rows:
                        fout.write(
                            json.dumps(
                                {
                                    "phase": f"greedy_step{step}",
                                    "added_candidate": L,
                                    **r,
                                }
                            )
                            + "\n"
                        )
                    cache[key] = (mean_p, mean_d, mean_by, rows)
                pack = cache[key]
                if best_pack is None or pack[1] > best_pack[1]:
                    best_L, best_pack = L, pack
            assert best_L is not None and best_pack is not None
            mean_p, mean_d, mean_by, _ = best_pack
            step_gain = mean_d - cur_d
            chosen.add(best_L)
            remaining.discard(best_L)
            entry = {
                "step": step,
                "added": best_L,
                "set": sorted(chosen),
                "mean_p2_wk": mean_p,
                "mean_delta_vs_isolate": mean_d,
                "step_gain": step_gain,
                "gap_to_baseline": mean_p - base_p,
                "mean_by_setting": mean_by,
            }
            greedy.append(entry)
            print(
                f"  step{step:02d} +L{best_L:02d} set={sorted(chosen)} "
                f"P={mean_p:.3f} ΔvsIso={mean_d:+.3f} stepGain={step_gain:+.3f} "
                f"vsBase={mean_p - base_p:+.3f} t={time.time() - t0:.0f}s",
                flush=True,
            )
            cur_d = mean_d
            if step_gain < args.greedy_min_step:
                print("  early stop: tiny gains", flush=True)
                break

        summary["greedy"] = greedy
        (args.out_dir / "greedy.json").write_text(json.dumps(greedy, indent=2))

        if len(pool_Ls) >= 2:
            print("\n=== POOL-ALL LAYERS ===", flush=True)
            key = frozenset(pool_Ls)
            if key not in cache:
                mean_p, mean_d, mean_by, rows = eval_layers(set(key))
                for r in rows:
                    fout.write(json.dumps({"phase": "pool_all", **r}) + "\n")
            else:
                mean_p, mean_d, mean_by, _ = cache[key]
            summary["pool_all"] = {
                "layers": sorted(pool_Ls),
                "mean_p2_wk": mean_p,
                "mean_delta_vs_isolate": mean_d,
                "gap_to_baseline": mean_p - base_p,
                "mean_by_setting": mean_by,
            }
            print(
                f"  pool_all ΔvsIso={mean_d:+.3f} P={mean_p:.3f} "
                f"vsBase={mean_p - base_p:+.3f}",
                flush=True,
            )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
