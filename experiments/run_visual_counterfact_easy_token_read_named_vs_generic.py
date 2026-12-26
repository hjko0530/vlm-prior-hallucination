#!/usr/bin/env python3
"""Easy oro: which query tokens read named-object prior into their residual?

Protocol (no_img, named vs generic \"object\")
---------------------------------------------
From bidirectional isolate (object↔out blocked both ways), selectively allow
ONE query position to attend object keys (all layers/heads). Object→out stays
blocked.

For each easy task:
  1) Refs: named/generic × {baseline, isolate}; capture hs + P(WK) on named
  2) Single-token open (named + generic, same *role* after object):
       - open query role r ∈ {?, Answer, ..., last}
       - measure named ΔP(WK) vs isolate
       - residual at that role: named_open vs generic_open (per layer cos / L2)
       - residual drift: named_open vs named_iso at that role
  3) For top-K roles by ΔP: per-layer open (that role × one layer) to locate
     when residual named↔generic diverges and when P recovers

Alignment (multi-token object names):
  Pre-object indices 0..obj0-1 identical.
  Post-object aligned by offset from '?' (role relative to question mark).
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

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)
from run_visual_counterfact_prior_leak_token_addback import (  # noqa: E402
    find_token_span,
    make_prompt,
    patch_token_reads_object,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_easy_token_read_named_vs_generic"
)


def score_p_wk_from_lp(lp, tok, wk_answers, cf_answer):
    def score_one(answer: str) -> float:
        best = None
        for form, fids in answer_forms(tok, answer):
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
        "margin": margin,
        "wk_ok": wk_lp > cf_lp,
    }


@torch.no_grad()
def forward_pack(
    model,
    processor,
    prompt,
    obj_span,
    *,
    mode: str,
    allowed_queries: set[int] | None = None,
    allowed_layers: set[int] | None = None,
    need_hs: bool = True,
    wk_answers=None,
    cf_answer=None,
):
    """mode: baseline | isolate | allow_queries"""
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "isolate":
        ctx = patch_token_reads_object(obj_span, set())
    else:
        ctx = patch_token_reads_object(
            obj_span, allowed_queries or set(), allowed_layers
        )
    with ctx:
        out = model(
            **inputs,
            output_hidden_states=need_hs,
            use_cache=False,
        )
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    hs = None
    if need_hs:
        hs = torch.stack([h[0].float().cpu() for h in out.hidden_states], dim=0)
    ids = inputs["input_ids"][0].tolist()
    score = None
    if wk_answers is not None and cf_answer is not None:
        score = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    del out
    return {"hs": hs, "ids": ids, "lp": lp, "score": score, "T": len(ids)}


def role_map(ids, labels, span):
    """Map role name → absolute index. Roles after object aligned by '?'."""
    obj_end = max(span)
    # find '?' after object
    qmark = None
    for i in range(obj_end + 1, len(ids)):
        if labels[i] == "?":
            qmark = i
            break
    roles = {}
    # pre-object by index string
    for i in range(min(span)):
        roles[f"pre:{i}:{labels[i]}"] = i
    # post-object relative to ?
    if qmark is not None:
        for i in range(qmark, len(ids)):
            rel = i - qmark
            roles[f"post:{rel}:{labels[i]}"] = i
    # also last
    roles["last"] = len(ids) - 1
    return roles, qmark


def cos_series(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    # a,b: [nL+1, d]
    return F.cosine_similarity(a, b, dim=-1).tolist()


def omc_series(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    return (1.0 - F.cosine_similarity(a, b, dim=-1)).tolist()


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--layer_top_k", type=int, default=4)
    p.add_argument("--skip_layer_sweep", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"], (ex["object"], t["object"])
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "category": t.get("category"),
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "setting": "no_img",
                "protocol": (
                    "from isolate, open one post-object query role to read object "
                    "(all L/H); compare named vs generic residual at that role; "
                    "object→out blocked; P(WK) on named"
                ),
            },
            indent=2,
        )
    )

    print(
        f"easy named↔generic token-read n={len(tasks)} "
        f"objects={[t['object'] for t in tasks]}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    print(f"nL={nL}", flush=True)

    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            obj = ex["object"]
            cat = t.get("category", "easy")
            print(f"\n######## {cat}/{obj} ########", flush=True)

            # --- build both prompts / spans / role maps ---
            packs_meta = {}
            for pmode, ostr in (("named", obj), ("generic", "object")):
                prompt = make_prompt(ostr)
                ids0 = build_chat_inputs(model, processor, prompt, None, None)[
                    "input_ids"
                ][0].tolist()
                labels = [tok.decode([i]) for i in ids0]
                span = find_token_span(tok, ids0, ostr)
                if not span:
                    raise RuntimeError(f"span missing {pmode} {ostr}")
                roles, qmark = role_map(ids0, labels, span)
                packs_meta[pmode] = {
                    "prompt": prompt,
                    "ids": ids0,
                    "labels": labels,
                    "span": span,
                    "roles": roles,
                    "qmark": qmark,
                    "T": len(ids0),
                }
                print(
                    f"  {pmode}: T={len(ids0)} span={span} qmark={qmark} "
                    f"last={labels[-1]!r}",
                    flush=True,
                )

            # shared post roles (relative to ?)
            n_roles = packs_meta["named"]
            g_roles = packs_meta["generic"]
            post_keys = sorted(
                k
                for k in n_roles["roles"]
                if k.startswith("post:") and k in g_roles["roles"]
            )
            print(f"  shared post roles n={len(post_keys)}: {post_keys}", flush=True)

            # --- refs ---
            refs = {}
            for pmode in ("named", "generic"):
                meta = packs_meta[pmode]
                for attn in ("baseline", "isolate"):
                    wk = ex["wk_answers"] if pmode == "named" else None
                    cf = ex["cf_answer"] if pmode == "named" else None
                    pack = forward_pack(
                        model,
                        processor,
                        meta["prompt"],
                        meta["span"],
                        mode=attn,
                        need_hs=True,
                        wk_answers=wk,
                        cf_answer=cf,
                    )
                    refs[(pmode, attn)] = pack
                    rec = {
                        "phase": "ref",
                        "object": obj,
                        "pmode": pmode,
                        "attn": attn,
                        "T": pack["T"],
                        "span": meta["span"],
                    }
                    if pack["score"]:
                        rec["p2_wk"] = pack["score"]["p2_wk"]
                    fout.write(json.dumps(rec) + "\n")

            base_p = refs[("named", "baseline")]["score"]["p2_wk"]
            iso_p = refs[("named", "isolate")]["score"]["p2_wk"]
            drop = base_p - iso_p
            print(
                f"  REF named base={base_p:.3f} iso={iso_p:.3f} drop={drop:+.3f}",
                flush=True,
            )

            # under isolate: named vs generic at last / each post role (should be ~identical)
            print("  --- isolate named↔generic residual (sanity) ---", flush=True)
            for role_key in post_keys:
                ni = n_roles["roles"][role_key]
                gi = g_roles["roles"][role_key]
                hn = refs[("named", "isolate")]["hs"][:, ni, :]
                hg = refs[("generic", "isolate")]["hs"][:, gi, :]
                omc = omc_series(hn, hg)
                rec = {
                    "phase": "iso_named_vs_generic",
                    "object": obj,
                    "role": role_key,
                    "named_idx": ni,
                    "generic_idx": gi,
                    "final_omc": omc[-1],
                    "mean_omc": float(np.mean(omc)),
                    "omc_layers": omc,
                }
                fout.write(json.dumps(rec) + "\n")
                if role_key in (post_keys[0], post_keys[-1], "post:0:?") or "last" in role_key:
                    print(
                        f"    {role_key:28s} finalΩ={omc[-1]:.4f} meanΩ={np.mean(omc):.4f}",
                        flush=True,
                    )

            # --- single role open ---
            print(
                "  --- single post-role open (named+generic; all layers) ---",
                flush=True,
            )
            role_rows = []
            for role_key in post_keys:
                ni = n_roles["roles"][role_key]
                gi = g_roles["roles"][role_key]
                # named with open
                n_open = forward_pack(
                    model,
                    processor,
                    n_roles["prompt"],
                    n_roles["span"],
                    mode="allow_queries",
                    allowed_queries={ni},
                    need_hs=True,
                    wk_answers=ex["wk_answers"],
                    cf_answer=ex["cf_answer"],
                )
                # generic with open (same role)
                g_open = forward_pack(
                    model,
                    processor,
                    g_roles["prompt"],
                    g_roles["span"],
                    mode="allow_queries",
                    allowed_queries={gi},
                    need_hs=True,
                )
                d_p = n_open["score"]["p2_wk"] - iso_p
                hn = n_open["hs"][:, ni, :]
                hg = g_open["hs"][:, gi, :]
                hn_iso = refs[("named", "isolate")]["hs"][:, ni, :]
                hg_iso = refs[("generic", "isolate")]["hs"][:, gi, :]
                # named_open vs generic_open (should diverge if named object injects prior)
                omc_ng = omc_series(hn, hg)
                # named_open vs named_iso (how much opening changed this token)
                omc_vs_iso = omc_series(hn, hn_iso)
                # generic_open vs generic_iso (control: opening generic object)
                omc_g_vs_iso = omc_series(hg, hg_iso)
                # differential: named drift − generic drift (prior-specific)
                # use final-layer vectors
                d_n = hn[-1] - hn_iso[-1]
                d_g = hg[-1] - hg_iso[-1]
                align_ng = float(
                    F.cosine_similarity(d_n.unsqueeze(0), d_g.unsqueeze(0)).item()
                )
                # excess named drift magnitude
                excess_l2 = float((d_n - d_g).norm().item())

                row = {
                    "phase": "single_role",
                    "object": obj,
                    "role": role_key,
                    "named_idx": ni,
                    "generic_idx": gi,
                    "token": n_roles["labels"][ni],
                    "p2_wk": n_open["score"]["p2_wk"],
                    "delta_vs_isolate": d_p,
                    "frac_of_drop": d_p / drop if drop > 1e-6 else None,
                    "omc_named_vs_generic_final": omc_ng[-1],
                    "omc_named_vs_generic_mean": float(np.mean(omc_ng)),
                    "omc_named_vs_generic_layers": omc_ng,
                    "omc_named_open_vs_iso_final": omc_vs_iso[-1],
                    "omc_named_open_vs_iso_layers": omc_vs_iso,
                    "omc_generic_open_vs_iso_final": omc_g_vs_iso[-1],
                    "align_delta_named_generic": align_ng,
                    "excess_named_delta_l2": excess_l2,
                    # first layer where named↔generic omc exceeds 0.01
                    "diverge_layer_omc001": int(
                        next(
                            (i for i, v in enumerate(omc_ng) if v > 0.01),
                            len(omc_ng) - 1,
                        )
                    ),
                    "diverge_layer_omc005": int(
                        next(
                            (i for i, v in enumerate(omc_ng) if v > 0.05),
                            len(omc_ng) - 1,
                        )
                    ),
                }
                fout.write(json.dumps(row) + "\n")
                role_rows.append(row)
                if abs(d_p) > 0.02 or omc_ng[-1] > 0.02:
                    print(
                        f"    {role_key:28s} ΔP={d_p:+.3f} P={n_open['score']['p2_wk']:.3f} "
                        f"Ω_n↔g={omc_ng[-1]:.3f} Ω_n_vs_iso={omc_vs_iso[-1]:.3f} "
                        f"divL@0.01={row['diverge_layer_omc001']} "
                        f"t={time.time()-t0:.0f}s",
                        flush=True,
                    )

            role_rows.sort(key=lambda r: -r["delta_vs_isolate"])
            print("  TOP by ΔP:", flush=True)
            for r in role_rows[:8]:
                print(
                    f"    {r['role']:28s} ΔP={r['delta_vs_isolate']:+.3f} "
                    f"Ω_n↔g={r['omc_named_vs_generic_final']:.3f} "
                    f"divL={r['diverge_layer_omc001']}",
                    flush=True,
                )

            # --- per-layer for top roles ---
            layer_best = []
            if not args.skip_layer_sweep:
                top = role_rows[: args.layer_top_k]
                print(
                    f"  --- per-layer open for top-{len(top)} roles ---",
                    flush=True,
                )
                for r0 in top:
                    role_key = r0["role"]
                    ni = r0["named_idx"]
                    gi = r0["generic_idx"]
                    best = {"delta": -1e9, "layer": None, "omc": None}
                    for L in range(nL):
                        n_open = forward_pack(
                            model,
                            processor,
                            n_roles["prompt"],
                            n_roles["span"],
                            mode="allow_queries",
                            allowed_queries={ni},
                            allowed_layers={L},
                            need_hs=True,
                            wk_answers=ex["wk_answers"],
                            cf_answer=ex["cf_answer"],
                        )
                        g_open = forward_pack(
                            model,
                            processor,
                            g_roles["prompt"],
                            g_roles["span"],
                            mode="allow_queries",
                            allowed_queries={gi},
                            allowed_layers={L},
                            need_hs=True,
                        )
                        d_p = n_open["score"]["p2_wk"] - iso_p
                        omc = float(
                            (
                                1.0
                                - F.cosine_similarity(
                                    n_open["hs"][-1, ni],
                                    g_open["hs"][-1, gi],
                                    dim=-1,
                                )
                            ).item()
                        )
                        # also mid: omc at layer L output (index L+1 in hs)
                        omc_at_L = float(
                            (
                                1.0
                                - F.cosine_similarity(
                                    n_open["hs"][L + 1, ni],
                                    g_open["hs"][L + 1, gi],
                                    dim=-1,
                                )
                            ).item()
                        )
                        rec = {
                            "phase": "role_layer",
                            "object": obj,
                            "role": role_key,
                            "layer": L,
                            "delta_vs_isolate": d_p,
                            "p2_wk": n_open["score"]["p2_wk"],
                            "omc_final_named_vs_generic": omc,
                            "omc_at_layer_named_vs_generic": omc_at_L,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        if d_p > best["delta"]:
                            best = {
                                "delta": d_p,
                                "layer": L,
                                "omc": omc,
                                "omc_at_L": omc_at_L,
                            }
                    layer_best.append(
                        {
                            "role": role_key,
                            "token": r0["token"],
                            "all_layer_delta": r0["delta_vs_isolate"],
                            "best_layer": best["layer"],
                            "best_delta": best["delta"],
                            "best_omc_final": best["omc"],
                        }
                    )
                    print(
                        f"    {role_key:28s} best L{best['layer']} "
                        f"ΔP={best['delta']:+.3f} (allL={r0['delta_vs_isolate']:+.3f}) "
                        f"Ω={best['omc']:.3f} t={time.time()-t0:.0f}s",
                        flush=True,
                    )

            task_sum = {
                "object": obj,
                "category": cat,
                "row_idx": t["row_idx"],
                "named_T": n_roles["T"],
                "generic_T": g_roles["T"],
                "named_span": n_roles["span"],
                "generic_span": g_roles["span"],
                "base_p2_wk": base_p,
                "iso_p2_wk": iso_p,
                "drop": drop,
                "top_roles": role_rows[:12],
                "layer_best": layer_best,
            }
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"{r['role']}(ΔP={r['delta_vs_isolate']:+.2f},Ω={r['omc_named_vs_generic_final']:.2f},L{r['diverge_layer_omc001']})"
            for r in s["top_roles"][:4]
        )
        print(
            f"  {s['object']:20s} drop={s['drop']:.2f} | {tops}",
            flush=True,
        )
    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
