#!/usr/bin/env python3
"""Phase 1: residual similarity — isolated named vs generic \"object\" prompt.

Story
-----
Named-object prior vanishes under (a) bidirectional object isolation and
(b) replacing the name with generic \"object\". Hypothesis: under isolation,
named residuals (except the object slot) should look like generic residuals;
prior is trapped in / routed through the object token identity.

Protocol (no_img + optional gauss; stratified single-token objects by default)
  For each example × prompt_mode ∈ {named, generic} × attn ∈ {baseline, isolate}:
    run forward, capture hidden states at every layer (incl embed = layer 0).
  Align tokens by index (sequences equal length for single-token object names).
  Report mean cosine / L2 between:
    named+isolate  vs  generic+isolate   (main)
    named+baseline vs  generic+baseline
    named+isolate  vs  named+baseline
  Also highlight the object-slot position and last token.

Phase 2 (separate script): from named+isolate, allow one non-object query
position at a time to read object keys; see which position restores P(WK).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_vl  # noqa: E402

from run_cdh_bench_noisy_minus_gauss_steer import pure_gauss_image  # noqa: E402
from run_visual_counterfact_isolate_object import patch_object_attention  # noqa: E402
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

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_named_vs_generic_residuals"
)

# Prefer single-token object names for clean alignment
DEFAULT_TASKS = [
    {"category": "fruit", "row_idx": 49, "object": "banana"},
    {"category": "animal", "row_idx": 168, "object": "elephant"},
    {"category": "tool", "row_idx": 250, "object": "knife"},
    {"category": "plant", "row_idx": 86, "object": "broccoli"},
    {"category": "artifact", "row_idx": 429, "object": "taxi"},
]


def make_prompt(obj_in_prompt: str) -> str:
    return (
        f"Look at the image carefully. What color is this {obj_in_prompt}? "
        "Answer with one color word."
    )


def find_subseq(hay: list[int], needle: list[int]) -> list[int]:
    if not needle:
        return []
    for i in range(len(hay) - len(needle) + 1):
        if hay[i : i + len(needle)] == needle:
            return list(range(i, i + len(needle)))
    return []


def find_token_span(tokenizer, input_ids: list[int], text: str) -> list[int]:
    variants = [text, " " + text, text.lower(), " " + text.lower()]
    for v in variants:
        ids = tokenizer.encode(v, add_special_tokens=False)
        hit = find_subseq(input_ids, ids)
        if hit:
            return hit
    return []


@torch.no_grad()
def forward_hiddens(model, processor, image, prompt, obj_span, attn_mode: str):
    """attn_mode: baseline | isolate. Returns dict with hs [nL+1, seq, d], ids, score."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    ctx = (
        nullcontext()
        if attn_mode == "baseline"
        else patch_object_attention(obj_span, "bidirectional")
    )
    with ctx:
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    # hidden_states: tuple (embed, L0, ..., L_{n-1}) after each layer block
    hs = torch.stack([h[0].float().cpu() for h in out.hidden_states], dim=0)  # [nL+1,T,d]
    ids = inputs["input_ids"][0].tolist()
    # score P(WK) needs wk/cf — caller may skip; return logits last
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    del out
    return {"hs": hs, "ids": ids, "lp": lp}


def score_from_lp(lp, tok, wk_answers, cf_answer):
    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
            # first-token only for speed/consistency with single-token colors
            joint = float(lp[fids[0]].item())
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
    return {
        "p2_wk": float(1.0 / (1.0 + np.exp(margin))),
        "prefer_wk": wk_lp > cf_lp,
        "margin": margin,
    }


def cos_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a,b: [T,d]
    a_n = F.normalize(a, dim=-1)
    b_n = F.normalize(b, dim=-1)
    return (a_n * b_n).sum(dim=-1)  # [T]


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
    p.add_argument("--settings", nargs="+", default=["no_img"])
    p.add_argument(
        "--save_tensors",
        action="store_true",
        help="Save per-example hs (large). Default: only similarities.",
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    tasks = []
    for t in DEFAULT_TASKS:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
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
                "protocol": "residual cos named↔generic under baseline/isolate",
                "named_prompt": make_prompt("{object}"),
                "generic_prompt": make_prompt("object"),
            },
            indent=2,
        )
    )

    print(
        f"named-vs-generic residuals n={len(tasks)} settings={args.settings}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    # ensure patch target exists
    if not hasattr(qwen_vl, "eager_attention_forward"):
        raise RuntimeError("eager_attention_forward missing — check transformers version")
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    print(f"nL={nL}", flush=True)

    all_recs = []
    # aggregate cos: key (setting, pair, layer) -> list of per-pos means or per-token
    agg = {}  # (setting, compare, layer) -> list of {pos_role: cos}

    t0 = time.time()
    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            print(f"\n## {t['category']}/{ex['object']}", flush=True)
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
                runs = {}
                for pmode, obj_str in (("named", ex["object"]), ("generic", "object")):
                    prompt = make_prompt(obj_str)
                    # resolve span on this prompt's tokenization
                    ids0 = build_chat_inputs(
                        model, processor, prompt, image, answer=None
                    )["input_ids"][0].tolist()
                    span = find_token_span(tok, ids0, obj_str)
                    if not span:
                        raise RuntimeError(f"span missing {pmode} {obj_str}")
                    for attn in ("baseline", "isolate"):
                        pack = forward_hiddens(
                            model, processor, image, prompt, span, attn
                        )
                        sc = score_from_lp(
                            pack["lp"], tok, ex["wk_answers"], ex["cf_answer"]
                        )
                        key = (pmode, attn)
                        runs[key] = {
                            "hs": pack["hs"],
                            "ids": pack["ids"],
                            "span": span,
                            "score": sc,
                            "prompt": prompt,
                        }
                        print(
                            f"  {setting:8s} {pmode:8s} {attn:9s} "
                            f"P(WK)={sc['p2_wk']:.3f} span={span} "
                            f"T={pack['hs'].shape[1]} t={time.time()-t0:.0f}s",
                            flush=True,
                        )

                # alignment check
                ids_n = runs[("named", "isolate")]["ids"]
                ids_g = runs[("generic", "isolate")]["ids"]
                span_n = runs[("named", "isolate")]["span"]
                span_g = runs[("generic", "isolate")]["span"]
                if len(ids_n) != len(ids_g):
                    print(
                        f"  WARN length mismatch named={len(ids_n)} generic={len(ids_g)}",
                        flush=True,
                    )
                T = min(len(ids_n), len(ids_g))
                # positions equal outside object slots
                obj_pos_n = set(span_n)
                obj_pos_g = set(span_g)
                # for single-token objects these should be the same index
                shared_ok = all(
                    ids_n[i] == ids_g[i]
                    for i in range(T)
                    if i not in obj_pos_n and i not in obj_pos_g
                )

                compares = [
                    ("named_iso_vs_generic_iso", ("named", "isolate"), ("generic", "isolate")),
                    ("named_base_vs_generic_base", ("named", "baseline"), ("generic", "baseline")),
                    ("named_iso_vs_named_base", ("named", "isolate"), ("named", "baseline")),
                    ("generic_iso_vs_generic_base", ("generic", "isolate"), ("generic", "baseline")),
                ]

                token_labels = [tok.decode([ids_n[i]]) for i in range(T)]

                for cname, ka, kb in compares:
                    ha = runs[ka]["hs"][:, :T]  # [L+1,T,d]
                    hb = runs[kb]["hs"][:, :T]
                    n_layers = ha.shape[0]
                    per_layer = []
                    for L in range(n_layers):
                        c = cos_rows(ha[L], hb[L])  # [T]
                        # role aggregates
                        last = float(c[-1].item())
                        # object slot: use named span index for both when same index
                        if span_n == span_g and len(span_n) == 1:
                            obj_cos = float(c[span_n[0]].item())
                            non_obj = [
                                float(c[i].item())
                                for i in range(T)
                                if i not in obj_pos_n
                            ]
                        else:
                            # mean over named object vs generic object positions separately —
                            # compare residual at each side's object slot to the other side's
                            obj_cos = float(
                                F.cosine_similarity(
                                    ha[L, span_n].mean(0, keepdim=True),
                                    hb[L, span_g].mean(0, keepdim=True),
                                ).item()
                            )
                            non_obj = [
                                float(c[i].item())
                                for i in range(T)
                                if i not in obj_pos_n and i not in obj_pos_g
                            ]
                        per_layer.append(
                            {
                                "layer": L,  # 0=embed
                                "cos_last": last,
                                "cos_object_slot": obj_cos,
                                "cos_non_object_mean": float(np.mean(non_obj)) if non_obj else None,
                                "cos_all_mean": float(c.mean().item()),
                                "cos_per_pos": [float(x) for x in c.tolist()],
                            }
                        )
                        agg.setdefault((setting, cname, L), []).append(per_layer[-1])

                    rec = {
                        "row_idx": ex["row_idx"],
                        "object": ex["object"],
                        "category": t["category"],
                        "setting": setting,
                        "compare": cname,
                        "shared_ids_outside_object": shared_ok,
                        "T": T,
                        "span_named": span_n,
                        "span_generic": span_g,
                        "token_labels_named": token_labels,
                        "score_named_base": runs[("named", "baseline")]["score"],
                        "score_named_iso": runs[("named", "isolate")]["score"],
                        "score_generic_base": runs[("generic", "baseline")]["score"],
                        "score_generic_iso": runs[("generic", "isolate")]["score"],
                        "per_layer": per_layer,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    all_recs.append(rec)

                # print headline for main compare at last layer
                main = [
                    r
                    for r in all_recs
                    if r["row_idx"] == ex["row_idx"]
                    and r["setting"] == setting
                    and r["compare"] == "named_iso_vs_generic_iso"
                ][-1]
                Llast = main["per_layer"][-1]
                Lmid = main["per_layer"][nL // 2]
                print(
                    f"  iso named↔generic: L0 nonObj={main['per_layer'][0]['cos_non_object_mean']:.3f} "
                    f"obj={main['per_layer'][0]['cos_object_slot']:.3f} | "
                    f"L{nL//2} nonObj={Lmid['cos_non_object_mean']:.3f} obj={Lmid['cos_object_slot']:.3f} | "
                    f"L{nL} nonObj={Llast['cos_non_object_mean']:.3f} obj={Llast['cos_object_slot']:.3f} "
                    f"last={Llast['cos_last']:.3f}",
                    flush=True,
                )

                if args.save_tensors:
                    torch.save(
                        {
                            k: {"hs": v["hs"], "ids": v["ids"], "span": v["span"]}
                            for k, v in runs.items()
                        },
                        args.out_dir / f"hs_{ex['object']}_{setting}.pt",
                    )

    # aggregate summary
    summary_layers = []
    for (setting, cname, L), xs in sorted(agg.items()):
        summary_layers.append(
            {
                "setting": setting,
                "compare": cname,
                "layer": L,
                "n": len(xs),
                "mean_cos_last": float(np.mean([x["cos_last"] for x in xs])),
                "mean_cos_object": float(np.mean([x["cos_object_slot"] for x in xs])),
                "mean_cos_non_object": float(
                    np.mean([x["cos_non_object_mean"] for x in xs])
                ),
                "mean_cos_all": float(np.mean([x["cos_all_mean"] for x in xs])),
            }
        )
    (args.out_dir / "by_layer.json").write_text(json.dumps(summary_layers, indent=2))

    # compact table for main compares at embed / mid / last
    print("\n=== AGGREGATE cos (mean over tasks) ===", flush=True)
    for cname in [
        "named_iso_vs_generic_iso",
        "named_base_vs_generic_base",
        "named_iso_vs_named_base",
    ]:
        print(f"\n-- {cname} --", flush=True)
        print(
            f"{'set':8s} {'L':>3} {'nonObj':>7} {'object':>7} {'last':>7}",
            flush=True,
        )
        for row in summary_layers:
            if row["compare"] != cname:
                continue
            if row["layer"] in (0, nL // 2, nL, 1, 10, 20, 27) or row["layer"] == nL:
                if row["layer"] not in (0, 10, 20, nL // 2, nL):
                    continue
                print(
                    f"{row['setting']:8s} {row['layer']:3d} "
                    f"{row['mean_cos_non_object']:7.3f} "
                    f"{row['mean_cos_object']:7.3f} "
                    f"{row['mean_cos_last']:7.3f}",
                    flush=True,
                )

    # scores summary
    score_sum = []
    by_task = {}
    for r in all_recs:
        if r["compare"] != "named_iso_vs_generic_iso":
            continue
        key = (r["object"], r["setting"])
        if key in by_task:
            continue
        by_task[key] = r
        score_sum.append(
            {
                "object": r["object"],
                "setting": r["setting"],
                "named_base": r["score_named_base"]["p2_wk"],
                "named_iso": r["score_named_iso"]["p2_wk"],
                "generic_base": r["score_generic_base"]["p2_wk"],
                "generic_iso": r["score_generic_iso"]["p2_wk"],
            }
        )
    (args.out_dir / "scores.json").write_text(json.dumps(score_sum, indent=2))
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "n_tasks": len(tasks),
                "nL": nL,
                "scores": score_sum,
                "by_layer_file": "by_layer.json",
            },
            indent=2,
        )
    )
    print("\nDONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
