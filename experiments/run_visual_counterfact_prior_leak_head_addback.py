#!/usr/bin/env python3
"""Find heads that leak world prior: add-back from object isolation.

Protocol (5 high-signal VC color tasks × no_img + gauss480):
  1) References: baseline (no mask), full bidirectional isolate
  2) Single-head add-back: isolate all, but allow outside→object on ONE head
  3) Layer add-back: allow outside→object for all heads in one layer
  4) Greedy: iteratively add the head with largest P(WK) gain
  5) Pairwise among top weak/single / greedy heads (super-additivity)

Throughout add-back phases, object→outside stays fully blocked (all heads).
Only outside→object edges are selectively restored.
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
    / "visual_counterfact_prior_leak_head_addback"
)
_ORIG = qwen_vl.eager_attention_forward

# High-signal tasks from isolate run (largest no_img P(WK) drop)
DEFAULT_TASKS = [
    {"row_idx": 387, "object": "screw"},
    {"row_idx": 184, "object": "fork"},
    {"row_idx": 175, "object": "faucet"},
    {"row_idx": 239, "object": "jack-o'-lantern"},
    {"row_idx": 160, "object": "dolphin"},
]


@contextmanager
def patch_outside_to_obj_allowlist(
    object_positions: list[int],
    allowed_heads: set[tuple[int, int]] | None,
    *,
    block_object_reads_out: bool = True,
):
    """Bidirectional isolate, except outside→object allowed on `allowed_heads`.

    allowed_heads=None  → full isolate (no outside→object)
    allowed_heads=set() → same
    allowed_heads={(L,h),...} → those heads may read object from non-object queries
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    allowed = allowed_heads if allowed_heads is not None else set()

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        nH = attn_weights.shape[1]
        L = int(getattr(module, "layer_idx", -1))
        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        if block_object_reads_out and obj_q.numel():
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
                allow_h = {h for (ell, h) in allowed if ell == L}
                for h in range(nH):
                    if h not in allow_h:
                        attn_weights[:, h, non_obj_q[:, None], obj_k[None, :]] = neg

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
def score_p_wk(
    model,
    processor,
    image,
    prompt,
    wk_answers,
    cf_answer,
    obj_span: list[int],
    allowed_heads: set[tuple[int, int]] | None,
    *,
    mode: str,
):
    """mode: baseline | isolate | allowlist"""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "isolate":
        ctx = patch_outside_to_obj_allowlist(obj_span, set())
    else:
        ctx = patch_outside_to_obj_allowlist(obj_span, allowed_heads)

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

    def score_one(answer: str):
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
    p.add_argument("--leak_thresh", type=float, default=0.20, help="ΔP(WK) vs isolate")
    p.add_argument("--greedy_steps", type=int, default=15)
    p.add_argument("--skip_single", action="store_true")
    p.add_argument("--skip_layer", action="store_true")
    p.add_argument("--skip_greedy", action="store_true")
    p.add_argument("--skip_pairwise", action="store_true")
    p.add_argument("--pairwise_top", type=int, default=12)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = []
    for t in DEFAULT_TASKS:
        ex = examples[t["row_idx"]]
        tasks.append(ex)
        assert ex["object"] == t["object"] or t["object"] in ex["object"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"row_idx": ex["row_idx"], "object": ex["object"], "wk": ex["wk_answer"], "cf": ex["cf_answer"]}
                    for ex in tasks
                ],
                "settings": args.settings,
                "leak_thresh": args.leak_thresh,
                "protocol": "outside→object add-back; object→outside always blocked",
            },
            indent=2,
        )
    )

    print(f"prior-leak head add-back n_tasks={len(tasks)} settings={args.settings}", flush=True)
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    nH = int(
        (model.config.text_config if hasattr(model.config, "text_config") else model.config).num_attention_heads
    )
    print(f"nL={nL} nH={nH} total_heads={nL*nH}", flush=True)

    # prepare images / prompts / spans
    packed = []
    for ex in tasks:
        prompt = make_prompt(
            "color", ex["object"], ex["wk_answer"], ex["cf_answer"], ex["row_idx"], args.seed
        )
        wk_img = decode_image(ex["original_image"])
        cf_img = decode_image(ex["counterfact_image"])
        wk_img, _ = resize_pair(wk_img, cf_img, args.max_side)
        gauss = pure_gauss_image(
            wk_img.size, sigma=args.sigma_pure, seed=stable_seed(ex["row_idx"], "gauss480")
        )
        entry = {"ex": ex, "prompt": prompt, "images": {"no_img": None, "gauss480": gauss}, "spans": {}}
        for setting in args.settings:
            ids = build_chat_inputs(
                model, processor, prompt, entry["images"][setting], answer=None
            )["input_ids"][0].tolist()
            span = find_token_span(tok, ids, ex["object"])
            if not span:
                raise RuntimeError(f"span missing {ex['object']} {setting}")
            entry["spans"][setting] = span
        packed.append(entry)

    def eval_mode(entry, setting, mode, allowed=None):
        return score_p_wk(
            model,
            processor,
            entry["images"][setting],
            entry["prompt"],
            entry["ex"]["wk_answers"],
            entry["ex"]["cf_answer"],
            entry["spans"][setting],
            allowed,
            mode=mode,
        )

    # ---- references ----
    refs = {}
    t0 = time.time()
    for entry in packed:
        rid = entry["ex"]["row_idx"]
        for setting in args.settings:
            b = eval_mode(entry, setting, "baseline")
            iso = eval_mode(entry, setting, "isolate")
            refs[(rid, setting)] = {"baseline": b, "isolate": iso}
            print(
                f"  REF {entry['ex']['object'][:20]:20s} {setting:8s} "
                f"base P={b['p2_wk']:.3f} iso P={iso['p2_wk']:.3f} "
                f"drop={b['p2_wk']-iso['p2_wk']:+.3f}",
                flush=True,
            )
    (args.out_dir / "references.json").write_text(
        json.dumps({f"{a}|{b}": v for (a, b), v in refs.items()}, indent=2, default=str)
    )

    summary = {"single_head_leakers": [], "layer": [], "greedy": [], "pairwise": []}

    # ---- 1) single-head ----
    single_path = args.out_dir / "single_head.jsonl"
    if not args.skip_single:
        print("\n=== SINGLE-HEAD add-back ===", flush=True)
        gain_by_head = {(L, h): [] for L in range(nL) for h in range(nH)}
        with single_path.open("w") as fout:
            for L in range(nL):
                for h in range(nH):
                    allowed = {(L, h)}
                    for entry in packed:
                        rid = entry["ex"]["row_idx"]
                        for setting in args.settings:
                            sc = eval_mode(entry, setting, "allowlist", allowed)
                            iso_p = refs[(rid, setting)]["isolate"]["p2_wk"]
                            base_p = refs[(rid, setting)]["baseline"]["p2_wk"]
                            d = sc["p2_wk"] - iso_p
                            rec = {
                                "phase": "single",
                                "head": f"L{L}H{h}",
                                "layer": L,
                                "head_idx": h,
                                "row_idx": rid,
                                "object": entry["ex"]["object"],
                                "setting": setting,
                                "p2_wk": sc["p2_wk"],
                                "delta_vs_isolate": d,
                                "delta_vs_baseline": sc["p2_wk"] - base_p,
                                "leak": d >= args.leak_thresh,
                            }
                            fout.write(json.dumps(rec) + "\n")
                            gain_by_head[(L, h)].append(d)
                    # progress each head
                    mean_g = float(np.mean(gain_by_head[(L, h)]))
                    if h == 0 or mean_g >= args.leak_thresh * 0.5:
                        print(
                            f"  L{L:02d}H{h:02d} meanΔP={mean_g:+.3f} t={time.time()-t0:.0f}s",
                            flush=True,
                        )
        # aggregate
        leakers = []
        for (L, h), gs in gain_by_head.items():
            # split by setting
            # gs order: for each task, for each setting
            arr = np.asarray(gs, dtype=np.float64).reshape(len(tasks), len(args.settings))
            mean_all = float(arr.mean())
            mean_by_set = {
                args.settings[j]: float(arr[:, j].mean()) for j in range(len(args.settings))
            }
            n_leak = int((arr >= args.leak_thresh).sum())
            both = all(mean_by_set[s] >= args.leak_thresh for s in args.settings)
            leakers.append(
                {
                    "head": f"L{L}H{h}",
                    "layer": L,
                    "head_idx": h,
                    "mean_delta": mean_all,
                    "mean_by_setting": mean_by_set,
                    "n_cells_leak": n_leak,
                    "leak_both_settings_mean": both,
                }
            )
        leakers.sort(key=lambda x: -x["mean_delta"])
        summary["single_head_leakers"] = leakers
        (args.out_dir / "single_head_ranked.json").write_text(json.dumps(leakers, indent=2))
        print("\nTop-15 single-head mean ΔP(WK):", flush=True)
        for x in leakers[:15]:
            print(
                f"  {x['head']}  meanΔ={x['mean_delta']:+.3f}  by={x['mean_by_setting']}  "
                f"both={x['leak_both_settings_mean']}",
                flush=True,
            )
    else:
        leakers = json.loads((args.out_dir / "single_head_ranked.json").read_text())

    # ---- 2) layer ----
    if not args.skip_layer:
        print("\n=== LAYER add-back ===", flush=True)
        layer_rows = []
        with (args.out_dir / "layer_addback.jsonl").open("w") as fout:
            for L in range(nL):
                allowed = {(L, h) for h in range(nH)}
                deltas = {s: [] for s in args.settings}
                for entry in packed:
                    rid = entry["ex"]["row_idx"]
                    for setting in args.settings:
                        sc = eval_mode(entry, setting, "allowlist", allowed)
                        d = sc["p2_wk"] - refs[(rid, setting)]["isolate"]["p2_wk"]
                        deltas[setting].append(d)
                        fout.write(
                            json.dumps(
                                {
                                    "phase": "layer",
                                    "layer": L,
                                    "row_idx": rid,
                                    "setting": setting,
                                    "delta_vs_isolate": d,
                                    "p2_wk": sc["p2_wk"],
                                }
                            )
                            + "\n"
                        )
                rec = {
                    "layer": L,
                    "mean_delta": float(np.mean([d for s in args.settings for d in deltas[s]])),
                    "mean_by_setting": {s: float(np.mean(deltas[s])) for s in args.settings},
                }
                layer_rows.append(rec)
                print(
                    f"  L{L:02d} meanΔ={rec['mean_delta']:+.3f} {rec['mean_by_setting']} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )
        layer_rows.sort(key=lambda x: -x["mean_delta"])
        summary["layer"] = layer_rows
        (args.out_dir / "layer_ranked.json").write_text(json.dumps(layer_rows, indent=2))

    # ---- 3) greedy ----
    if not args.skip_greedy:
        print("\n=== GREEDY add-back ===", flush=True)
        # Restrict pool: top single-head + heads from top layers
        pool: list[tuple[int, int]] = []
        for x in leakers[:80]:
            pool.append((x["layer"], x["head_idx"]))
        if summary.get("layer"):
            for lr in summary["layer"][:5]:
                L = lr["layer"]
                for h in range(nH):
                    pool.append((L, h))
        # unique
        seen = set()
        remaining = []
        for c in pool:
            if c not in seen:
                seen.add(c)
                remaining.append(c)
        print(f"  greedy pool size={len(remaining)}", flush=True)

        chosen: list[tuple[int, int]] = []
        greedy_log = []
        cur_allowed: set[tuple[int, int]] = set()
        # cache current P for each cell
        def cell_p(entry, setting, allowed):
            if not allowed:
                return refs[(entry["ex"]["row_idx"], setting)]["isolate"]["p2_wk"]
            return eval_mode(entry, setting, "allowlist", allowed)["p2_wk"]

        cur_p = {}
        for entry in packed:
            rid = entry["ex"]["row_idx"]
            for setting in args.settings:
                cur_p[(rid, setting)] = refs[(rid, setting)]["isolate"]["p2_wk"]

        for step in range(args.greedy_steps):
            best = None
            best_gain = -1e9
            best_new_p = None
            for L, h in remaining:
                trial = set(cur_allowed) | {(L, h)}
                gains = []
                new_ps = {}
                for entry in packed:
                    rid = entry["ex"]["row_idx"]
                    for setting in args.settings:
                        p_new = eval_mode(entry, setting, "allowlist", trial)["p2_wk"]
                        new_ps[(rid, setting)] = p_new
                        gains.append(p_new - cur_p[(rid, setting)])
                mean_g = float(np.mean(gains))
                if mean_g > best_gain:
                    best_gain = mean_g
                    best = (L, h)
                    best_new_p = new_ps
            assert best is not None and best_new_p is not None
            L, h = best
            cur_allowed = set(cur_allowed) | {best}
            cur_p = best_new_p
            chosen.append(best)
            remaining = [c for c in remaining if c != best]
            abs_delta = float(
                np.mean(
                    [
                        cur_p[(entry["ex"]["row_idx"], s)]
                        - refs[(entry["ex"]["row_idx"], s)]["isolate"]["p2_wk"]
                        for entry in packed
                        for s in args.settings
                    ]
                )
            )
            rec = {
                "step": step + 1,
                "added": f"L{L}H{h}",
                "mean_step_gain": best_gain,
                "mean_delta_vs_isolate": abs_delta,
                "set": [f"L{a}H{b}" for a, b in chosen],
            }
            greedy_log.append(rec)
            print(
                f"  step{step+1:02d} +{rec['added']} stepΔ={best_gain:+.3f} "
                f"cumΔvsIso={abs_delta:+.3f} t={time.time()-t0:.0f}s",
                flush=True,
            )
            if best_gain < 0.01 and step >= 2:
                print("  early stop: tiny gains", flush=True)
                break
        summary["greedy"] = greedy_log
        (args.out_dir / "greedy.json").write_text(json.dumps(greedy_log, indent=2))

    # ---- 4) pairwise among candidates ----
    if not args.skip_pairwise:
        print("\n=== PAIRWISE (restricted) ===", flush=True)
        # candidates: top single mean, plus weak singles 0.05-thresh, plus greedy set
        cands = []
        for x in leakers:
            if x["mean_delta"] >= args.leak_thresh:
                cands.append((x["layer"], x["head_idx"]))
            elif x["mean_delta"] >= 0.05:
                cands.append((x["layer"], x["head_idx"]))
        if summary.get("greedy"):
            for rec in summary["greedy"]:
                name = rec["added"]
                L = int(name.split("H")[0][1:])
                h = int(name.split("H")[1])
                cands.append((L, h))
        # unique preserve order
        seen = set()
        uniq = []
        for c in cands:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        uniq = uniq[: args.pairwise_top]
        print(f"  pairwise pool n={len(uniq)}: {[f'L{a}H{b}' for a,b in uniq]}", flush=True)
        pair_rows = []
        with (args.out_dir / "pairwise.jsonl").open("w") as fout:
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    h1, h2 = uniq[i], uniq[j]
                    # alone gains already in leakers
                    def mean_delta(allowed):
                        ds = []
                        for entry in packed:
                            rid = entry["ex"]["row_idx"]
                            for setting in args.settings:
                                sc = eval_mode(entry, setting, "allowlist", allowed)
                                ds.append(sc["p2_wk"] - refs[(rid, setting)]["isolate"]["p2_wk"])
                        return float(np.mean(ds))

                    g1 = mean_delta({h1})
                    g2 = mean_delta({h2})
                    g12 = mean_delta({h1, h2})
                    synergy = g12 - g1 - g2
                    rec = {
                        "h1": f"L{h1[0]}H{h1[1]}",
                        "h2": f"L{h2[0]}H{h2[1]}",
                        "g1": g1,
                        "g2": g2,
                        "g12": g12,
                        "synergy": synergy,
                        "synergistic": synergy >= 0.10 and g1 < args.leak_thresh and g2 < args.leak_thresh,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    pair_rows.append(rec)
                    if rec["synergistic"] or synergy >= 0.15:
                        print(
                            f"  {rec['h1']}+{rec['h2']} g12={g12:+.3f} "
                            f"(g1={g1:+.3f} g2={g2:+.3f}) syn={synergy:+.3f}",
                            flush=True,
                        )
        pair_rows.sort(key=lambda x: -x["synergy"])
        summary["pairwise"] = pair_rows[:50]
        (args.out_dir / "pairwise_top.json").write_text(json.dumps(pair_rows[:50], indent=2))

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
