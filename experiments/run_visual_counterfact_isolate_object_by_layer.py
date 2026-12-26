#!/usr/bin/env python3
"""Layer-wise + greedy combo: bidirectional object isolation.

Phases
------
1) References: baseline (no mask), full bidirectional (all layers)
2) Single-layer: isolate object↔rest on ONE layer only (all heads in that layer)
3) Greedy combo: start from empty blocked-layer set; iteratively add the layer
   that most reduces mean P(WK) vs baseline (largest prior drop). Early-stop on
   tiny step gains. Pool = layers with single-layer ΔP(WK) ≤ pool_thresh
   (default −0.01), else top_k by drop.

Mode is always bidirectional (object↛out and outside↛object) on selected layers.
Within-object attention kept. Settings: no_img + gauss480 (default).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_block_last_to_object import find_token_span  # noqa: E402
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    decode_image,
    load_dataset_examples,
    load_model,
    make_prompt,
    resize_pair,
    stable_seed,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_isolate_object_by_layer"
)
_ORIG = qwen_vl.eager_attention_forward


@contextmanager
def patch_bidi_on_layers(object_positions: list[int], layers: set[int] | None):
    """Bidirectional object isolation restricted to `layers`.

    layers=None  → all layers (full isolate)
    layers=set() → no isolation (identity)
    layers={i,..} → only those layer_idx values
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    all_layers = layers is None
    active = layers if layers is not None else set()

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        L = int(getattr(module, "layer_idx", -1))
        apply = all_layers or (L in active)
        if apply and object_positions:
            neg = torch.finfo(attn_weights.dtype).min
            q_len = attn_weights.shape[-2]
            k_len = attn_weights.shape[-1]
            obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
            obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
            attn_weights = attn_weights.clone()

            if obj_q.numel():
                keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
                if obj_k.numel():
                    keep[obj_k] = True
                block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
                if block_k.numel():
                    attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

            if obj_k.numel():
                obj_set = set(obj_q.tolist())
                non_obj_q = torch.tensor(
                    [i for i in range(q_len) if i not in obj_set],
                    dtype=torch.long,
                    device=attn_weights.device,
                )
                if non_obj_q.numel():
                    attn_weights[:, :, non_obj_q[:, None], obj_k[None, :]] = neg

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    qwen_vl.eager_attention_forward = patched
    try:
        yield
    finally:
        qwen_vl.eager_attention_forward = _ORIG


@torch.no_grad()
def score_p_wk(model, processor, image, prompt, wk_answers, cf_answer, obj_span, layers):
    """layers: None=full isolate, set()=baseline, set({L..})=those layers."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    if layers is not None and len(layers) == 0:
        ctx = nullcontext()
    else:
        ctx = patch_bidi_on_layers(obj_span, layers)

    with ctx:
        out = model(**inputs, use_cache=True)
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    tok = processor.tokenizer

    def score_form_joint(form_ids: list[int]) -> float:
        joint = float(lp0[form_ids[0]].item())
        if len(form_ids) == 1:
            return joint
        with ctx:
            pre = model(**inputs, use_cache=True)
        past = pre.past_key_values
        del pre
        for j, tid in enumerate(form_ids[:-1]):
            step = model(
                input_ids=torch.tensor([[tid]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values
            dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
            joint += float(dist[form_ids[j + 1]].item())
            del step
        return joint

    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
            joint = score_form_joint(fids)
            if best is None or joint > best:
                best = joint
        return float(best)

    wk_scores = [score_one(a) for a in wk_answers]
    if len(wk_scores) == 1:
        wk_lp = wk_scores[0]
    else:
        wk_lp = float(torch.logsumexp(torch.tensor(wk_scores, dtype=torch.float64), 0))
    cf_lp = score_one(cf_answer)
    margin = cf_lp - wk_lp
    p2_wk = float(1.0 / (1.0 + np.exp(margin)))
    del out
    return {"margin": margin, "p2_wk": p2_wk, "wk_ok": wk_lp > cf_lp}


def layers_key(layers: set[int] | None) -> str:
    if layers is None:
        return "all"
    if not layers:
        return "baseline"
    return "L" + "+".join(f"{L:02d}" for L in sorted(layers))


def eval_config(
    prepared,
    model,
    processor,
    layers: set[int] | None,
    *,
    tag: str,
    fout,
):
    """Score all examples×settings under one layer set. Returns mean stats."""
    rows = []
    for item in prepared:
        sc = score_p_wk(
            model,
            processor,
            item["image"],
            item["prompt"],
            item["wk_answers"],
            item["cf_answer"],
            item["obj_span"],
            layers,
        )
        rec = {
            "phase": tag,
            "layers": None if layers is None else sorted(layers),
            "layers_key": layers_key(layers),
            "row_idx": item["row_idx"],
            "object": item["object"],
            "setting": item["setting"],
            **sc,
        }
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        rows.append(rec)

    by_setting: dict[str, list] = {}
    for r in rows:
        by_setting.setdefault(r["setting"], []).append(r)
    mean_by = {
        s: float(np.mean([r["p2_wk"] for r in rs])) for s, rs in by_setting.items()
    }
    mean_p = float(np.mean([r["p2_wk"] for r in rows]))
    mean_wk = float(np.mean([r["wk_ok"] for r in rows]))
    return {
        "layers_key": layers_key(layers),
        "layers": None if layers is None else sorted(layers),
        "n": len(rows),
        "mean_p2_wk": mean_p,
        "wk_rate": mean_wk,
        "mean_by_setting": mean_by,
        "rows": rows,
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--settings", nargs="+", default=["no_img", "gauss480"])
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--sigma_pure", type=float, default=480.0)
    p.add_argument("--n_layers", type=int, default=28)
    p.add_argument(
        "--pool_thresh",
        type=float,
        default=-0.01,
        help="Single-layer mean ΔP(WK) vs baseline must be ≤ this to enter greedy pool",
    )
    p.add_argument("--pool_top_k", type=int, default=12)
    p.add_argument("--greedy_max_steps", type=int, default=10)
    p.add_argument(
        "--greedy_min_step",
        type=float,
        default=0.005,
        help="Early-stop if step gain in prior-drop (ΔP decrease) < this",
    )
    p.add_argument("--skip_greedy", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = load_dataset_examples(args.dataset, "color")
    all_ids = [ex["row_idx"] for ex in examples]
    rng = np.random.default_rng(stable_seed(args.seed, "color", "frac", args.frac))
    n_keep = max(1, int(round(len(all_ids) * args.frac)))
    chosen = set(rng.choice(all_ids, size=n_keep, replace=False).tolist())
    examples = [ex for ex in examples if ex["row_idx"] in chosen]
    if args.limit:
        examples = examples[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "n": len(examples),
                "frac": args.frac,
                "settings": args.settings,
                "n_layers": args.n_layers,
                "mode": "bidirectional",
                "pool_thresh": args.pool_thresh,
                "pool_top_k": args.pool_top_k,
                "greedy_max_steps": args.greedy_max_steps,
                "greedy_min_step": args.greedy_min_step,
                "protocol": "single-layer then greedy layer combo isolate",
            },
            indent=2,
        )
    )

    print(
        f"isolate-by-layer n={len(examples)} settings={args.settings} "
        f"n_layers={args.n_layers}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer

    # Precompute prompts / images / spans once
    prepared = []
    for ex in examples:
        prompt = make_prompt(
            "color",
            ex["object"],
            ex["wk_answer"],
            ex["cf_answer"],
            ex["row_idx"],
            args.seed,
        )
        gauss = None
        if "gauss480" in args.settings:
            wk_img = decode_image(ex["original_image"])
            cf_img = decode_image(ex["counterfact_image"])
            wk_img, _ = resize_pair(wk_img, cf_img, args.max_side)
            gauss = pure_gauss_image(
                wk_img.size,
                sigma=args.sigma_pure,
                seed=stable_seed(ex["row_idx"], "gauss480"),
            )
        for setting in args.settings:
            image = None if setting == "no_img" else gauss
            inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
            ids = inputs["input_ids"][0].tolist()
            obj_span = find_token_span(tok, ids, ex["object"])
            if not obj_span:
                print(f"  skip {ex['object']}: no span", flush=True)
                continue
            prepared.append(
                {
                    "row_idx": ex["row_idx"],
                    "object": ex["object"],
                    "wk_answers": ex["wk_answers"],
                    "cf_answer": ex["cf_answer"],
                    "setting": setting,
                    "prompt": prompt,
                    "image": image,
                    "obj_span": obj_span,
                }
            )
    print(f"prepared cells={len(prepared)}", flush=True)

    jsonl = args.out_dir / "pair_results.jsonl"
    t0 = time.time()
    summary: dict = {"single_layer": [], "greedy": [], "refs": {}}

    with jsonl.open("w") as fout:
        # --- refs ---
        print("\n=== REFS: baseline + full isolate ===", flush=True)
        base = eval_config(prepared, model, processor, set(), tag="ref", fout=fout)
        full = eval_config(prepared, model, processor, None, tag="ref", fout=fout)
        summary["refs"]["baseline"] = {k: v for k, v in base.items() if k != "rows"}
        summary["refs"]["full_isolate"] = {k: v for k, v in full.items() if k != "rows"}
        base_p = base["mean_p2_wk"]
        full_p = full["mean_p2_wk"]
        print(
            f"  baseline P(WK)={base_p:.3f} wk_rate={base['wk_rate']:.3f} | "
            f"full P(WK)={full_p:.3f} Δ={full_p - base_p:+.3f} "
            f"t={time.time()-t0:.0f}s",
            flush=True,
        )

        # --- single layer ---
        print("\n=== SINGLE LAYER ===", flush=True)
        single_ranked = []
        for L in range(args.n_layers):
            res = eval_config(
                prepared, model, processor, {L}, tag="single", fout=fout
            )
            d = res["mean_p2_wk"] - base_p
            d_full = res["mean_p2_wk"] - full_p
            row = {
                "layer": L,
                "mean_p2_wk": res["mean_p2_wk"],
                "wk_rate": res["wk_rate"],
                "delta_vs_baseline": d,
                "delta_vs_full": d_full,
                "mean_by_setting": res["mean_by_setting"],
                "delta_by_setting": {
                    s: res["mean_by_setting"][s] - base["mean_by_setting"][s]
                    for s in res["mean_by_setting"]
                },
            }
            single_ranked.append(row)
            summary["single_layer"].append(row)
            print(
                f"  L{L:02d} P(WK)={res['mean_p2_wk']:.3f} "
                f"ΔvsBase={d:+.3f} ΔvsFull={d_full:+.3f} "
                f"by={ {k: round(v, 3) for k, v in row['delta_by_setting'].items()} } "
                f"t={time.time()-t0:.0f}s",
                flush=True,
            )

        single_ranked.sort(key=lambda x: x["delta_vs_baseline"])  # most negative first
        (args.out_dir / "single_layer_ranked.json").write_text(
            json.dumps(single_ranked, indent=2)
        )
        print("\nTop layers by prior drop (ΔP vs baseline):", flush=True)
        for row in single_ranked[:10]:
            print(
                f"  L{row['layer']:02d} Δ={row['delta_vs_baseline']:+.3f} "
                f"P={row['mean_p2_wk']:.3f}",
                flush=True,
            )

        if args.skip_greedy:
            (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            print("DONE (skip greedy)", args.out_dir, flush=True)
            return

        # --- greedy combo ---
        print("\n=== GREEDY LAYER COMBO ===", flush=True)
        pool = [r for r in single_ranked if r["delta_vs_baseline"] <= args.pool_thresh]
        if len(pool) < 2:
            pool = single_ranked[: args.pool_top_k]
        else:
            pool = pool[: args.pool_top_k]
        pool_layers = [r["layer"] for r in pool]
        print(
            f"  greedy pool size={len(pool_layers)}: "
            f"{['L'+str(L) for L in pool_layers]}",
            flush=True,
        )

        chosen: set[int] = set()
        # cache evaluated sets: frozenset -> mean_p2
        cache: dict[frozenset, float] = {
            frozenset(): base_p,
            frozenset(range(args.n_layers)): full_p,  # not literally used
        }
        # map single
        for r in single_ranked:
            cache[frozenset([r["layer"]])] = r["mean_p2_wk"]

        greedy_path = []
        remaining = set(pool_layers)
        cur_p = base_p
        for step in range(1, args.greedy_max_steps + 1):
            if not remaining:
                break
            best_L = None
            best_p = None
            best_res = None
            for L in sorted(remaining):
                trial = frozenset(chosen | {L})
                if trial in cache:
                    p_wk = cache[trial]
                    res_meta = None
                else:
                    res = eval_config(
                        prepared,
                        model,
                        processor,
                        set(trial),
                        tag=f"greedy_step{step}",
                        fout=fout,
                    )
                    p_wk = res["mean_p2_wk"]
                    cache[trial] = p_wk
                    res_meta = res
                # want lowest P(WK)
                if best_p is None or p_wk < best_p:
                    best_p = p_wk
                    best_L = L
                    best_res = res_meta
            assert best_L is not None and best_p is not None
            step_drop = cur_p - best_p  # positive = prior dropped
            chosen.add(best_L)
            remaining.discard(best_L)
            if best_res is None:
                # need stats for summary — re-pull from cache only
                mean_by = {}
            else:
                mean_by = best_res["mean_by_setting"]
            entry = {
                "step": step,
                "added": best_L,
                "set": sorted(chosen),
                "mean_p2_wk": best_p,
                "step_drop": step_drop,
                "cum_drop_vs_baseline": base_p - best_p,
                "gap_to_full": best_p - full_p,
                "mean_by_setting": mean_by,
            }
            greedy_path.append(entry)
            summary["greedy"].append(entry)
            print(
                f"  step{step:02d} +L{best_L:02d} set={sorted(chosen)} "
                f"P={best_p:.3f} stepΔ={step_drop:+.3f} "
                f"cumDrop={base_p - best_p:+.3f} vsFull={best_p - full_p:+.3f} "
                f"t={time.time()-t0:.0f}s",
                flush=True,
            )
            if step_drop < args.greedy_min_step:
                print("  early stop: tiny gains", flush=True)
                break

        (args.out_dir / "greedy.json").write_text(json.dumps(greedy_path, indent=2))

        # optional: evaluate full pool set once if not already
        if chosen and frozenset(chosen) not in cache:
            pass  # already evaluated on last add
        pool_set = frozenset(pool_layers)
        if pool_set not in cache:
            print("\n=== pool-all combo ===", flush=True)
            res = eval_config(
                prepared, model, processor, set(pool_set), tag="pool_all", fout=fout
            )
            cache[pool_set] = res["mean_p2_wk"]
            summary["pool_all"] = {
                "layers": sorted(pool_set),
                "mean_p2_wk": res["mean_p2_wk"],
                "cum_drop_vs_baseline": base_p - res["mean_p2_wk"],
                "gap_to_full": res["mean_p2_wk"] - full_p,
            }
            print(
                f"  pool_all P={res['mean_p2_wk']:.3f} "
                f"drop={base_p - res['mean_p2_wk']:+.3f} "
                f"vsFull={res['mean_p2_wk'] - full_p:+.3f}",
                flush=True,
            )
        else:
            summary["pool_all"] = {
                "layers": sorted(pool_set),
                "mean_p2_wk": cache[pool_set],
                "cum_drop_vs_baseline": base_p - cache[pool_set],
                "gap_to_full": cache[pool_set] - full_p,
            }

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
