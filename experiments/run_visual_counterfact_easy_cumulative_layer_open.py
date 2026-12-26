#!/usr/bin/env python3
"""Cumulative layer open: isolate → open layers 0..n for a fixed query role.

Targets (named prompt, no_img, easy oro tasks):
  - assistant <|im_start|>  (post-? role near answer head)
  - last \\n                (decode position)

Protocol
  Start: full bidirectional isolate (object↔out blocked).
  For n = -1 (isolate), 0, 1, ..., nL-1, all:
    allow the chosen query to read object on layers {0..n} (all heads);
    object→out stays blocked.
  Report:
    (1) P(WK) vs n; marginal ΔP when adding layer n
    (2) residual at the query token: open≤n vs open≤n-1
        — Ω=1-cos, L2, |Δ‖h‖|, cos(Δh, h_base−h_iso) if available
    Also named↔generic Ω at final residual for each n (optional control).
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
    / "visual_counterfact_easy_cumulative_layer_open"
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
    allowed_queries: set[int] | None,
    allowed_layers: set[int] | None,
    mode: str,
    need_hs: bool = True,
    wk_answers=None,
    cf_answer=None,
):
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
        out = model(**inputs, output_hidden_states=need_hs, use_cache=False)
    lp = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
    hs = None
    if need_hs:
        hs = torch.stack([h[0].float().cpu() for h in out.hidden_states], dim=0)
    score = None
    if wk_answers is not None:
        score = score_p_wk_from_lp(lp, processor.tokenizer, wk_answers, cf_answer)
    ids = inputs["input_ids"][0].tolist()
    del out
    return {"hs": hs, "ids": ids, "lp": lp, "score": score, "T": len(ids)}


ALL_ROLES = (
    "im_start",
    "last",
    "qmark",
    "im_end_user",
    "post_user_nl",
    "asst_role",
)


def find_roles(labels: list[str], span: list[int]):
    """Post-object functional / chat roles used in prior-leak readout.

    Keys: im_start, last, qmark, im_end_user, post_user_nl, asst_role.
    """
    obj_end = max(span)
    qmark = None
    for i in range(obj_end + 1, len(labels)):
        if labels[i].strip() == "?":
            qmark = i
            break
    if qmark is None:
        raise RuntimeError("no ? after object")
    # assistant im_start: first <|im_start|> after user im_end after ?
    im_start = None
    im_end_user = None
    post_user_nl = None
    asst_role = None
    for i in range(qmark, len(labels)):
        if labels[i] == "<|im_end|>" and im_end_user is None:
            im_end_user = i
            if i + 1 < len(labels) and labels[i + 1] == "\n":
                post_user_nl = i + 1
        if labels[i] == "<|im_start|>" and im_end_user is not None:
            im_start = i
            if i + 1 < len(labels) and labels[i + 1].strip().lower() == "assistant":
                asst_role = i + 1
            break
    last = len(labels) - 1
    if im_start is None:
        raise RuntimeError("assistant <|im_start|> not found")
    return {
        "im_start": im_start,
        "last": last,
        "qmark": qmark,
        "im_end_user": im_end_user,
        "post_user_nl": post_user_nl,
        "asst_role": asst_role,
    }


def vec_metrics(a: torch.Tensor, b: torch.Tensor, prior_dir: torch.Tensor | None = None):
    """Compare vectors a vs b (same shape [d] or broadcast)."""
    cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    delta = a - b
    l2 = float(delta.norm().item())
    na = float(a.norm().item())
    nb = float(b.norm().item())
    out = {
        "cos": cos,
        "omega": 1.0 - cos,
        "l2": l2,
        "norm_a": na,
        "norm_b": nb,
        "d_norm": na - nb,
        "abs_d_norm": abs(na - nb),
    }
    if prior_dir is not None:
        pd = prior_dir
        if pd.norm() > 1e-8 and delta.norm() > 1e-8:
            out["align_prior"] = float(
                F.cosine_similarity(delta.unsqueeze(0), pd.unsqueeze(0)).item()
            )
            out["proj_on_prior"] = float(
                (delta * F.normalize(pd, dim=0)).sum().item()
            )
        else:
            out["align_prior"] = 0.0
            out["proj_on_prior"] = 0.0
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument(
        "--roles",
        nargs="+",
        default=["im_start", "last"],
        choices=list(ALL_ROLES),
    )
    p.add_argument("--skip_generic", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "color")}
    task_specs = json.loads(args.tasks_json.read_text())
    tasks = []
    for t in task_specs:
        ex = examples[t["row_idx"]]
        assert ex["object"] == t["object"]
        tasks.append({**t, "ex": ex})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                    }
                    for t in tasks
                ],
                "roles": args.roles,
                "protocol": (
                    "named; isolate then cumulatively open layers 0..n for one "
                    "query role to read object; metrics: ΔP, Ω=1-cos, L2, "
                    "Δ‖h‖, align to (h_base−h_iso); optional named↔generic Ω"
                ),
            },
            indent=2,
        )
    )

    print(
        f"cumulative layer open n={len(tasks)} roles={args.roles} "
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
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)[
                "input_ids"
            ][0].tolist()
            labels = [tok.decode([i]) for i in ids]
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"span missing {obj}")
            roles = find_roles(labels, span)
            role_str = " ".join(
                f"{k}={roles[k]}({labels[roles[k]]!r})"
                if roles.get(k) is not None
                else f"{k}=None"
                for k in ALL_ROLES
            )
            print(
                f"\n######## {obj} T={len(ids)} span={span} {role_str} ########",
                flush=True,
            )

            # refs
            base = forward_pack(
                model, processor, prompt, span,
                allowed_queries=None, allowed_layers=None, mode="baseline",
                need_hs=True, wk_answers=ex["wk_answers"], cf_answer=ex["cf_answer"],
            )
            iso = forward_pack(
                model, processor, prompt, span,
                allowed_queries=None, allowed_layers=None, mode="isolate",
                need_hs=True, wk_answers=ex["wk_answers"], cf_answer=ex["cf_answer"],
            )
            drop = base["score"]["p2_wk"] - iso["score"]["p2_wk"]
            print(
                f"  REF base={base['score']['p2_wk']:.3f} iso={iso['score']['p2_wk']:.3f} "
                f"drop={drop:+.3f}",
                flush=True,
            )
            for tag, pack in (("baseline", base), ("isolate", iso)):
                fout.write(
                    json.dumps(
                        {
                            "phase": "ref",
                            "object": obj,
                            "config": tag,
                            "p2_wk": pack["score"]["p2_wk"],
                        }
                    )
                    + "\n"
                )

            # generic isolate/baseline for optional Ω_ng (same role via ? align)
            gen_meta = None
            if not args.skip_generic:
                gprompt = make_prompt("object")
                gids = build_chat_inputs(model, processor, gprompt, None, None)[
                    "input_ids"
                ][0].tolist()
                glabels = [tok.decode([i]) for i in gids]
                gspan = find_token_span(tok, gids, "object")
                groles = find_roles(glabels, gspan)
                gen_meta = {
                    "prompt": gprompt,
                    "span": gspan,
                    "roles": groles,
                    "iso": forward_pack(
                        model, processor, gprompt, gspan,
                        allowed_queries=None, allowed_layers=None, mode="isolate",
                        need_hs=True,
                    ),
                }

            task_sum = {
                "object": obj,
                "row_idx": t["row_idx"],
                "span": span,
                "roles": {k: roles[k] for k in ALL_ROLES},
                "base_p2_wk": base["score"]["p2_wk"],
                "iso_p2_wk": iso["score"]["p2_wk"],
                "drop": drop,
                "by_role": {},
            }

            for role_name in args.roles:
                qi = roles.get(role_name)
                if qi is None:
                    print(f"  SKIP role={role_name} (missing)", flush=True)
                    continue
                prior_dir = base["hs"][-1, qi] - iso["hs"][-1, qi]
                print(
                    f"  --- cumulative open role={role_name} q={qi} "
                    f"{labels[qi]!r} ---",
                    flush=True,
                )

                # n=-1 → isolate; n=0..nL-1 → layers 0..n; n=nL → all layers
                states = []  # list of dicts indexed by step
                # isolate as step -1
                states.append(
                    {
                        "n_max": -1,
                        "layers": [],
                        "pack": iso,
                        "p2_wk": iso["score"]["p2_wk"],
                    }
                )

                for n_max in list(range(nL)) + [None]:
                    # None = all layers
                    if n_max is None:
                        allow_L = None
                        tag_n = nL  # sentinel "all"
                        layer_list = list(range(nL))
                    else:
                        allow_L = set(range(0, n_max + 1))
                        tag_n = n_max
                        layer_list = list(range(0, n_max + 1))

                    pack = forward_pack(
                        model,
                        processor,
                        prompt,
                        span,
                        allowed_queries={qi},
                        allowed_layers=allow_L,
                        mode="allow_queries",
                        need_hs=True,
                        wk_answers=ex["wk_answers"],
                        cf_answer=ex["cf_answer"],
                    )
                    states.append(
                        {
                            "n_max": tag_n if n_max is not None else "all",
                            "layers": layer_list,
                            "pack": pack,
                            "p2_wk": pack["score"]["p2_wk"],
                        }
                    )

                # also run generic cumulative for Ω_ng if requested
                gen_states = None
                if gen_meta is not None and gen_meta["roles"].get(role_name) is not None:
                    gqi = gen_meta["roles"][role_name]
                    gen_states = [
                        {"n_max": -1, "pack": gen_meta["iso"]}
                    ]
                    for n_max in list(range(nL)) + [None]:
                        allow_L = (
                            None if n_max is None else set(range(0, n_max + 1))
                        )
                        tag_n = "all" if n_max is None else n_max
                        gpack = forward_pack(
                            model,
                            processor,
                            gen_meta["prompt"],
                            gen_meta["span"],
                            allowed_queries={gqi},
                            allowed_layers=allow_L,
                            mode="allow_queries",
                            need_hs=True,
                        )
                        gen_states.append({"n_max": tag_n, "pack": gpack})
                else:
                    gen_states = None

                curve = []
                for i, st in enumerate(states):
                    h = st["pack"]["hs"][-1, qi]  # final residual at query
                    h_iso = iso["hs"][-1, qi]
                    vs_iso = vec_metrics(h, h_iso, prior_dir=prior_dir)

                    marg = None
                    if i > 0:
                        h_prev = states[i - 1]["pack"]["hs"][-1, qi]
                        # marginal: open≤n vs open≤n-1  (a=current, b=prev)
                        marg = vec_metrics(h, h_prev, prior_dir=prior_dir)
                        # also compare at the newly opened layer's output if applicable
                        # hs index: embed=0, after layer k = k+1
                        n_added = None
                        if isinstance(st["n_max"], int):
                            n_added = st["n_max"]
                        elif st["n_max"] == "all" and isinstance(
                            states[i - 1]["n_max"], int
                        ):
                            # jump from last single to all — skip special
                            n_added = None
                        if n_added is not None and n_added >= 0:
                            # residual right after layer n_added
                            depth = n_added + 1
                            hm = vec_metrics(
                                st["pack"]["hs"][depth, qi],
                                states[i - 1]["pack"]["hs"][depth, qi],
                                prior_dir=(
                                    base["hs"][depth, qi] - iso["hs"][depth, qi]
                                ),
                            )
                            marg["at_new_layer_depth"] = depth
                            marg["at_new_layer"] = hm

                    row = {
                        "phase": "cumulative",
                        "object": obj,
                        "role": role_name,
                        "query_idx": qi,
                        "token": labels[qi],
                        "n_max": st["n_max"],
                        "n_layers_open": (
                            len(st["layers"]) if st["n_max"] != -1 else 0
                        ),
                        "p2_wk": st["p2_wk"],
                        "delta_p_vs_iso": st["p2_wk"] - iso["score"]["p2_wk"],
                        "frac_of_drop": (
                            (st["p2_wk"] - iso["score"]["p2_wk"]) / drop
                            if drop > 1e-6
                            else None
                        ),
                        "vs_iso": vs_iso,
                    }
                    if i > 0:
                        prev_p = states[i - 1]["p2_wk"]
                        row["marginal_delta_p"] = st["p2_wk"] - prev_p
                        row["marginal_vs_prev_final"] = marg
                        row["prev_n_max"] = states[i - 1]["n_max"]

                    if gen_states is not None:
                        gqi = gen_meta["roles"][role_name]
                        hg = gen_states[i]["pack"]["hs"][-1, gqi]
                        ng = vec_metrics(h, hg)
                        row["omega_named_vs_generic"] = ng["omega"]
                        row["l2_named_vs_generic"] = ng["l2"]
                        if prior_dir is not None and prior_dir.norm() > 1e-8:
                            delta_ng = h - hg
                            if delta_ng.norm() > 1e-8:
                                row["proj_named_minus_generic_on_prior"] = float(
                                    (
                                        delta_ng
                                        * F.normalize(prior_dir, dim=0)
                                    ).sum().item()
                                )
                            else:
                                row["proj_named_minus_generic_on_prior"] = 0.0

                    fout.write(json.dumps(row) + "\n")
                    curve.append(row)

                # summarize peaks
                # (1) largest marginal |ΔP| when adding a layer (skip isolate→L0 only noise, include all steps except first)
                marg_p = [
                    (r["n_max"], r.get("marginal_delta_p", 0.0))
                    for r in curve
                    if r["n_max"] != -1 and "marginal_delta_p" in r
                ]
                # only integer n_max steps (adding one layer)
                marg_p_one = [
                    (n, dp)
                    for n, dp in marg_p
                    if isinstance(n, int)
                ]
                best_p = max(marg_p_one, key=lambda x: abs(x[1])) if marg_p_one else None

                # (2) largest marginal omega / l2
                marg_om = []
                marg_l2 = []
                marg_aln = []
                for r in curve:
                    if r["n_max"] == -1 or "marginal_vs_prev_final" not in r:
                        continue
                    if not isinstance(r["n_max"], int):
                        continue
                    m = r["marginal_vs_prev_final"]
                    marg_om.append((r["n_max"], m["omega"], m["l2"], m.get("align_prior"), m.get("proj_on_prior")))
                    marg_l2.append((r["n_max"], m["l2"]))
                    if m.get("align_prior") is not None:
                        marg_aln.append((r["n_max"], m.get("proj_on_prior", 0.0)))

                best_om = max(marg_om, key=lambda x: x[1]) if marg_om else None
                best_l2 = max(marg_l2, key=lambda x: x[1]) if marg_l2 else None
                best_proj = max(marg_aln, key=lambda x: abs(x[1])) if marg_aln else None

                # named↔generic peaks (absolute L2 / |proj on prior|)
                ng_l2 = [
                    (r["n_max"], r.get("l2_named_vs_generic") or 0.0)
                    for r in curve
                    if isinstance(r["n_max"], int)
                ]
                ng_proj = [
                    (
                        r["n_max"],
                        r.get("proj_named_minus_generic_on_prior") or 0.0,
                    )
                    for r in curve
                    if isinstance(r["n_max"], int)
                ]
                best_ng_l2 = max(ng_l2, key=lambda x: x[1]) if ng_l2 else None
                best_ng_proj = (
                    max(ng_proj, key=lambda x: abs(x[1])) if ng_proj else None
                )

                # top layers by prior restore (marginal ΔP > 0)
                top_prior = sorted(
                    [(n, dp) for n, dp in marg_p_one if dp > 0],
                    key=lambda x: -x[1],
                )[:6]

                print(
                    f"    P curve (iso→…): "
                    + " ".join(
                        f"n{r['n_max']}={r['p2_wk']:.3f}"
                        for r in curve
                        if r["n_max"] in (-1, 0, 7, 8, 15, 23, "all")
                        or (
                            isinstance(r["n_max"], int)
                            and r.get("marginal_delta_p", 0) > 0.05
                        )
                    ),
                    flush=True,
                )
                if best_p:
                    print(
                        f"    (1) max |marginal ΔP| at adding L{best_p[0]}: "
                        f"ΔP={best_p[1]:+.4f}",
                        flush=True,
                    )
                if best_om:
                    print(
                        f"    (2) max marginal Ω at adding L{best_om[0]}: "
                        f"Ω={best_om[1]:.4f} L2={best_om[2]:.2f} "
                        f"align_prior={best_om[3]} proj={best_om[4]}",
                        flush=True,
                    )
                if best_l2:
                    print(
                        f"        max marginal L2 at adding L{best_l2[0]}: "
                        f"L2={best_l2[1]:.2f}",
                        flush=True,
                    )
                if best_proj:
                    print(
                        f"        max |proj on prior dir| at adding L{best_proj[0]}: "
                        f"proj={best_proj[1]:+.2f}",
                        flush=True,
                    )
                if best_ng_l2:
                    print(
                        f"    (3) max named↔generic L2 @ n_max=L{best_ng_l2[0]}: "
                        f"L2={best_ng_l2[1]:.2f}",
                        flush=True,
                    )
                if best_ng_proj:
                    print(
                        f"        max |n−g proj on prior| @ n_max=L{best_ng_proj[0]}: "
                        f"proj={best_ng_proj[1]:+.2f}",
                        flush=True,
                    )
                if top_prior:
                    print(
                        "    top prior-restore layers: "
                        + ", ".join(f"L{n}(+{dp:.3f})" for n, dp in top_prior),
                        flush=True,
                    )
                print(f"    t={time.time()-t0:.0f}s", flush=True)

                task_sum["by_role"][role_name] = {
                    "query_idx": qi,
                    "token": labels[qi],
                    "best_marginal_delta_p_layer": best_p[0] if best_p else None,
                    "best_marginal_delta_p": best_p[1] if best_p else None,
                    "best_marginal_omega_layer": best_om[0] if best_om else None,
                    "best_marginal_omega": best_om[1] if best_om else None,
                    "best_marginal_l2_layer": best_l2[0] if best_l2 else None,
                    "best_marginal_l2": best_l2[1] if best_l2 else None,
                    "best_marginal_proj_layer": best_proj[0] if best_proj else None,
                    "best_marginal_proj": best_proj[1] if best_proj else None,
                    "best_ng_l2_layer": best_ng_l2[0] if best_ng_l2 else None,
                    "best_ng_l2": best_ng_l2[1] if best_ng_l2 else None,
                    "best_ng_proj_layer": best_ng_proj[0] if best_ng_proj else None,
                    "best_ng_proj": best_ng_proj[1] if best_ng_proj else None,
                    "top_prior_restore_layers": [
                        {"layer": n, "marginal_delta_p": dp} for n, dp in top_prior
                    ],
                    "curve": [
                        {
                            "n_max": r["n_max"],
                            "p2_wk": r["p2_wk"],
                            "delta_p_vs_iso": r["delta_p_vs_iso"],
                            "marginal_delta_p": r.get("marginal_delta_p"),
                            "marg_omega": (
                                r.get("marginal_vs_prev_final", {}) or {}
                            ).get("omega"),
                            "marg_l2": (
                                r.get("marginal_vs_prev_final", {}) or {}
                            ).get("l2"),
                            "marg_d_norm": (
                                r.get("marginal_vs_prev_final", {}) or {}
                            ).get("d_norm"),
                            "marg_align_prior": (
                                r.get("marginal_vs_prev_final", {}) or {}
                            ).get("align_prior"),
                            "marg_proj_on_prior": (
                                r.get("marginal_vs_prev_final", {}) or {}
                            ).get("proj_on_prior"),
                            "omega_named_vs_generic": r.get(
                                "omega_named_vs_generic"
                            ),
                            "l2_named_vs_generic": r.get("l2_named_vs_generic"),
                            "proj_named_minus_generic_on_prior": r.get(
                                "proj_named_minus_generic_on_prior"
                            ),
                            "vs_iso_omega": r["vs_iso"]["omega"],
                            "vs_iso_l2": r["vs_iso"]["l2"],
                        }
                        for r in curve
                    ],
                }

            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== CROSS-TASK PEAKS ===", flush=True)
    for s in all_summaries:
        for role, info in s["by_role"].items():
            print(
                f"  {s['object']:20s} {role:10s} "
                f"max|ΔP|@L{info['best_marginal_delta_p_layer']}={info['best_marginal_delta_p']}  "
                f"maxΩ@L{info['best_marginal_omega_layer']}={info['best_marginal_omega']}  "
                f"maxL2@L{info['best_marginal_l2_layer']}={info['best_marginal_l2']}  "
                f"max|proj|@L{info['best_marginal_proj_layer']}={info['best_marginal_proj']}",
                flush=True,
            )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
