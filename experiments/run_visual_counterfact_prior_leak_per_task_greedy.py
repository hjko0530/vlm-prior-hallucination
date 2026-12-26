#!/usr/bin/env python3
"""Per-task greedy add-back after stratified single head/layer scan.

Reads rankings from visual_counterfact_prior_leak_per_task_stratified/, then
for each task separately:
  1) greedy open heads from that task's top pool (outside→object)
  2) greedy open layers from that task's top pool

Hypothesis: single head/layer Δ is tiny; combinations may restore more prior.
"""
from __future__ import annotations

import json
import os
import sys
import time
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
from run_visual_counterfact_prior_leak_per_task_stratified import (  # noqa: E402
    DEFAULT_TASKS,
)

SCAN_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_leak_per_task_stratified"
)
OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_prior_leak_per_task_greedy"
)


def parse_head(s: str) -> tuple[int, int]:
    # L7H23
    L = int(s.split("H")[0][1:])
    h = int(s.split("H")[1])
    return L, h


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--scan_dir", type=Path, default=SCAN_DEFAULT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--sigma_pure", type=float, default=480.0)
    p.add_argument("--settings", nargs="+", default=["no_img", "gauss480"])
    p.add_argument("--head_pool", type=int, default=20)
    p.add_argument("--layer_pool", type=int, default=8)
    p.add_argument("--greedy_max_steps", type=int, default=10)
    p.add_argument("--greedy_min_step", type=float, default=0.005)
    p.add_argument("--n_heads", type=int, default=0)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    summary_scan = args.scan_dir / "summary.json"
    if not summary_scan.exists():
        raise SystemExit(f"scan not finished: missing {summary_scan}")

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = []
    for t in DEFAULT_TASKS:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        # load rankings
        cat, obj = t["category"], t["object"]
        task_json = args.scan_dir / f"task_{cat}_{obj.replace(' ', '_')}.json"
        heads_json = args.scan_dir / f"task_{cat}_{obj.replace(' ', '_')}_heads_ranked.json"
        if not task_json.exists() or not heads_json.exists():
            raise SystemExit(f"missing rankings for {obj}")
        meta = json.loads(task_json.read_text())
        heads = json.loads(heads_json.read_text())
        layers = meta.get("all_layers") or meta.get("top_layers")
        if not layers:
            raise SystemExit(f"no layers for {obj}")
        tasks.append(
            {
                **t,
                "ex": ex,
                "refs": meta["refs"],
                "heads_ranked": heads,
                "layers_ranked": layers,
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "scan_dir": str(args.scan_dir),
                "tasks": [
                    {
                        "category": t["category"],
                        "object": t["object"],
                        "row_idx": t["row_idx"],
                    }
                    for t in tasks
                ],
                "settings": args.settings,
                "head_pool": args.head_pool,
                "layer_pool": args.layer_pool,
                "greedy_max_steps": args.greedy_max_steps,
                "greedy_min_step": args.greedy_min_step,
                "protocol": "per-task greedy open heads/layers from isolate",
            },
            indent=2,
        )
    )

    print(
        f"per-task greedy n={len(tasks)} objects={[t['object'] for t in tasks]}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    nH = args.n_heads or int(cfg.num_attention_heads)
    print(f"nH={nH}", flush=True)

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
            "refs": t["refs"],
            "heads_ranked": t["heads_ranked"],
            "layers_ranked": t["layers_ranked"],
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

    def mean_delta(entry, allowed: set[tuple[int, int]] | None) -> tuple[float, dict]:
        """allowed=None → baseline; empty set → isolate; else allowlist."""
        by = {}
        ds = []
        for setting in args.settings:
            iso = entry["refs"][setting]["isolate"]
            if allowed is None:
                sc = score(entry, setting, "baseline")
            elif len(allowed) == 0:
                sc = score(entry, setting, "isolate", set())
            else:
                sc = score(entry, setting, "allowlist", allowed)
            d = sc["p2_wk"] - iso
            by[setting] = d
            ds.append(d)
        return float(np.mean(ds)), by

    t0 = time.time()
    all_results = []
    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for entry in packed:
            obj = entry["ex"]["object"]
            cat = entry["category"]
            print(f"\n######## GREEDY {cat}/{obj} ########", flush=True)

            # verify iso
            iso_mean, _ = mean_delta(entry, set())
            base_mean, _ = mean_delta(entry, None)
            print(
                f"  baseΔvsIso={base_mean:+.3f} (should≈drop) iso_check={iso_mean:+.3f}",
                flush=True,
            )

            # --- head greedy ---
            pool_heads = [
                parse_head(x["head"]) for x in entry["heads_ranked"][: args.head_pool]
            ]
            print(
                f"  head pool={[f'L{L}H{h}' for L,h in pool_heads[:8]]}...",
                flush=True,
            )
            chosen: set[tuple[int, int]] = set()
            remaining = set(pool_heads)
            cur_d = 0.0
            head_path = []
            cache: dict[frozenset, float] = {frozenset(): 0.0}

            for step in range(1, args.greedy_max_steps + 1):
                if not remaining:
                    break
                best = None
                best_d = None
                best_by = None
                for cand in sorted(remaining):
                    trial = frozenset(chosen | {cand})
                    if trial not in cache:
                        d, by = mean_delta(entry, set(trial))
                        cache[trial] = d
                        fout.write(
                            json.dumps(
                                {
                                    "phase": "head_greedy_probe",
                                    "object": obj,
                                    "category": cat,
                                    "step": step,
                                    "candidate": f"L{cand[0]}H{cand[1]}",
                                    "set": [f"L{L}H{h}" for L, h in sorted(trial)],
                                    "mean_delta": d,
                                    "by_setting": by,
                                }
                            )
                            + "\n"
                        )
                    d = cache[trial]
                    if best_d is None or d > best_d:
                        best, best_d = cand, d
                        # by may be missing if cached — recompute lightly only for winner later
                assert best is not None and best_d is not None
                d, by = mean_delta(entry, set(chosen | {best}))
                cache[frozenset(chosen | {best})] = d
                step_gain = d - cur_d
                chosen.add(best)
                remaining.discard(best)
                rec = {
                    "step": step,
                    "added": f"L{best[0]}H{best[1]}",
                    "set": [f"L{L}H{h}" for L, h in sorted(chosen)],
                    "mean_delta": d,
                    "step_gain": step_gain,
                    "frac_of_drop": d / base_mean if base_mean > 1e-6 else None,
                    "by_setting": by,
                }
                head_path.append(rec)
                fout.write(json.dumps({"phase": "head_greedy", "object": obj, "category": cat, **rec}) + "\n")
                print(
                    f"  H-step{step:02d} +L{best[0]}H{best[1]} set={rec['set']} "
                    f"Δ={d:+.3f} gain={step_gain:+.3f} "
                    f"fracDrop={rec['frac_of_drop']:.2f} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                cur_d = d
                if step_gain < args.greedy_min_step:
                    print("  head early stop", flush=True)
                    break

            # --- layer greedy ---
            layers_sorted = sorted(
                entry["layers_ranked"], key=lambda x: -x["mean_delta"]
            )
            pool_layers = [x["layer"] for x in layers_sorted[: args.layer_pool]]
            print(f"  layer pool={pool_layers}", flush=True)
            chosen_L: set[int] = set()
            remaining_L = set(pool_layers)
            cur_d = 0.0
            layer_path = []
            cache_L: dict[frozenset, float] = {frozenset(): 0.0}

            for step in range(1, args.greedy_max_steps + 1):
                if not remaining_L:
                    break
                best_L, best_d = None, None
                for L in sorted(remaining_L):
                    trial = frozenset(chosen_L | {L})
                    if trial not in cache_L:
                        allowed = {(ell, h) for ell in trial for h in range(nH)}
                        d, by = mean_delta(entry, allowed)
                        cache_L[trial] = d
                        fout.write(
                            json.dumps(
                                {
                                    "phase": "layer_greedy_probe",
                                    "object": obj,
                                    "category": cat,
                                    "step": step,
                                    "candidate": L,
                                    "set": sorted(trial),
                                    "mean_delta": d,
                                    "by_setting": by,
                                }
                            )
                            + "\n"
                        )
                    d = cache_L[trial]
                    if best_d is None or d > best_d:
                        best_L, best_d = L, d
                assert best_L is not None and best_d is not None
                allowed = {(ell, h) for ell in (chosen_L | {best_L}) for h in range(nH)}
                d, by = mean_delta(entry, allowed)
                cache_L[frozenset(chosen_L | {best_L})] = d
                step_gain = d - cur_d
                chosen_L.add(best_L)
                remaining_L.discard(best_L)
                rec = {
                    "step": step,
                    "added": best_L,
                    "set": sorted(chosen_L),
                    "mean_delta": d,
                    "step_gain": step_gain,
                    "frac_of_drop": d / base_mean if base_mean > 1e-6 else None,
                    "by_setting": by,
                }
                layer_path.append(rec)
                fout.write(
                    json.dumps({"phase": "layer_greedy", "object": obj, "category": cat, **rec})
                    + "\n"
                )
                print(
                    f"  L-step{step:02d} +L{best_L:02d} set={rec['set']} "
                    f"Δ={d:+.3f} gain={step_gain:+.3f} "
                    f"fracDrop={rec['frac_of_drop']:.2f} t={time.time()-t0:.0f}s",
                    flush=True,
                )
                cur_d = d
                if step_gain < args.greedy_min_step:
                    print("  layer early stop", flush=True)
                    break

            task_res = {
                "category": cat,
                "object": obj,
                "base_delta_vs_isolate": base_mean,
                "head_greedy": head_path,
                "layer_greedy": layer_path,
                "head_final_delta": head_path[-1]["mean_delta"] if head_path else 0.0,
                "layer_final_delta": layer_path[-1]["mean_delta"] if layer_path else 0.0,
                "head_final_frac": head_path[-1]["frac_of_drop"] if head_path else 0.0,
                "layer_final_frac": layer_path[-1]["frac_of_drop"] if layer_path else 0.0,
            }
            all_results.append(task_res)
            (args.out_dir / f"greedy_{cat}_{obj.replace(' ', '_')}.json").write_text(
                json.dumps(task_res, indent=2)
            )

    (args.out_dir / "summary.json").write_text(json.dumps(all_results, indent=2))
    print("\n=== GREEDY SUMMARY ===", flush=True)
    for r in all_results:
        print(
            f"  {r['category']:8s} {r['object']:12s} drop≈{r['base_delta_vs_isolate']:.3f} "
            f"heads→Δ={r['head_final_delta']:+.3f} ({100*(r['head_final_frac'] or 0):.0f}%) "
            f"layers→Δ={r['layer_final_delta']:+.3f} ({100*(r['layer_final_frac'] or 0):.0f}%)",
            flush=True,
        )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
