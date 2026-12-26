#!/usr/bin/env python3
"""Phase 2 flip: which keys inject prior when the object is allowed to read them?

From named-prompt + bidirectional isolate, selectively allow object-span
*queries* to attend specific *past* key positions (causal: key < object).

Dual readout (needed because outside→object blocked ⇒ last never sees object):
  RESIDUAL: object→keys open, outside→object STILL blocked
            → Δ object residual vs isolate (1-cos, L2) + alignment with (h_base−h_iso)
  ANSWER:   object→keys open, outside→object UNBLOCKED
            → ΔP(WK) vs isolate  (path: object reads key → writes prior → last reads object)

Protocol
  refs: baseline, isolate, ans_all_past_keys (object may read all past keys; outside free)
  single-key + semantic bundles + greedy multi-key

Hypothesis (bimodal oro):
  HARD: opening question keys (What/color/this) restores prior into object + P(WK)
  EASY: object already has prior under isolate-of-object→out; opening keys moves
        residual less in the prior direction / answer already recoverable via outside→obj alone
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

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    answer_forms,
    build_chat_inputs,
    load_dataset_examples,
    load_model,
)

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "visual_counterfact_object_reads_key_addback"
)
_ORIG = qwen_vl.eager_attention_forward


def make_prompt(obj: str) -> str:
    return (
        f"Look at the image carefully. What color is this {obj}? "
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
    for v in [text, " " + text, text.lower(), " " + text.lower()]:
        ids = tokenizer.encode(v, add_special_tokens=False)
        hit = find_subseq(input_ids, ids)
        if hit:
            return hit
    return []


@contextmanager
def patch_object_reads_keys(
    object_positions: list[int],
    allowed_keys: set[int] | None,
    allowed_layers: set[int] | None = None,
    *,
    block_outside_reads_object: bool = True,
):
    """Bidirectional isolate, except object may attend allowlisted keys.

    allowed_keys=None/empty → full isolate (object only sees object span)
    allowed_keys={i,..} → object queries may also attend those key indices
    Object may always attend within its own span.
    Outside→object remains blocked when block_outside_reads_object=True.
    """
    if not object_positions:
        yield
        return
    obj = torch.tensor(sorted(set(object_positions)), dtype=torch.long)
    allow_k = set(allowed_keys or [])
    allow_L = allowed_layers

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = qwen_vl.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen_vl.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        neg = torch.finfo(attn_weights.dtype).min
        q_len = attn_weights.shape[-2]
        k_len = attn_weights.shape[-1]
        L = int(getattr(module, "layer_idx", -1))
        layer_on = allow_L is None or L in allow_L

        obj_q = obj[(obj >= 0) & (obj < q_len)].to(attn_weights.device)
        obj_k = obj[(obj >= 0) & (obj < k_len)].to(attn_weights.device)
        attn_weights = attn_weights.clone()

        # object → out: keep object keys + (if layer_on) allowlisted keys
        if obj_q.numel():
            keep = torch.zeros(k_len, dtype=torch.bool, device=attn_weights.device)
            if obj_k.numel():
                keep[obj_k] = True
            if layer_on:
                for ki in allow_k:
                    if 0 <= ki < k_len:
                        keep[ki] = True
            block_k = (~keep).nonzero(as_tuple=False).squeeze(-1)
            if block_k.numel():
                attn_weights[:, :, obj_q[:, None], block_k[None, :]] = neg

        # outside → object: always blocked (isolate that edge)
        if block_outside_reads_object and obj_k.numel():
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


def _score_from_logits(lp0, tok, wk_answers, cf_answer, ctx, model, inputs, device):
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
    return {
        "margin": margin,
        "p2_wk": float(1.0 / (1.0 + np.exp(margin))),
        "wk_ok": wk_lp > cf_lp,
    }


def _obj_vec(hs: torch.Tensor, span: list[int]) -> torch.Tensor:
    """Mean over object span. hs: [nL+1, T, d] → [nL+1, d]"""
    return hs[:, span, :].mean(dim=1)


def residual_deltas(
    hs: torch.Tensor,
    hs_iso: torch.Tensor,
    span: list[int],
    last_idx: int,
    hs_base: torch.Tensor | None = None,
):
    """Compare opened vs isolate residuals at object slot and last token.

    If hs_base given, also report how much Δh aligns with (h_base − h_iso)
    ('prior direction' restored into the object slot).
    """
    obj = _obj_vec(hs, span)
    obj_iso = _obj_vec(hs_iso, span)
    last = hs[:, last_idx, :]
    last_iso = hs_iso[:, last_idx, :]

    def pack(a, b, a_base=None):
        # a,b: [nL+1,d]
        cos = F.cosine_similarity(a, b, dim=-1)  # [nL+1]
        l2 = (a - b).norm(dim=-1)
        na = a.norm(dim=-1)
        nb = b.norm(dim=-1)
        out = {
            "cos": cos.tolist(),
            "one_minus_cos": (1.0 - cos).tolist(),
            "l2": l2.tolist(),
            "norm": na.tolist(),
            "norm_iso": nb.tolist(),
            "d_norm": (na - nb).tolist(),
            "mean_omc": float((1.0 - cos).mean().item()),
            "max_omc": float((1.0 - cos).max().item()),
            "argmax_layer": int((1.0 - cos).argmax().item()),
            "final_omc": float((1.0 - cos)[-1].item()),
            "final_l2": float(l2[-1].item()),
            "final_d_norm": float((na - nb)[-1].item()),
        }
        if a_base is not None:
            d_open = a - b
            d_base = a_base - b
            align = F.cosine_similarity(d_open, d_base, dim=-1)
            # projection length of Δopen onto unit Δbase
            db_n = F.normalize(d_base, dim=-1)
            proj = (d_open * db_n).sum(dim=-1)
            base_norm = d_base.norm(dim=-1).clamp_min(1e-8)
            frac_along = proj / base_norm
            out["align_cos"] = align.tolist()
            out["frac_along_base"] = frac_along.tolist()
            out["final_align_cos"] = float(align[-1].item())
            out["final_frac_along"] = float(frac_along[-1].item())
            out["mean_align_cos"] = float(align.mean().item())
        return out

    obj_base = _obj_vec(hs_base, span) if hs_base is not None else None
    last_base = hs_base[:, last_idx, :] if hs_base is not None else None
    return {
        "object": pack(obj, obj_iso, obj_base),
        "last": pack(last, last_iso, last_base),
    }


@torch.no_grad()
def run_forward(
    model,
    processor,
    prompt,
    wk_answers,
    cf_answer,
    obj_span: list[int],
    allowed_keys: set[int] | None,
    *,
    mode: str,
    need_hs: bool = True,
    block_outside: bool | None = None,
):
    """mode: baseline | isolate | allow_keys

    block_outside:
      True  → residual probe (outside cannot read object)
      False → answer probe (outside can read object; object still only sees allow_keys)
      None  → True for isolate/allow_keys, ignored for baseline
    """
    inputs = build_chat_inputs(model, processor, prompt, None, answer=None)
    if mode == "baseline":
        ctx = nullcontext()
    elif mode == "isolate":
        bo = True if block_outside is None else block_outside
        ctx = patch_object_reads_keys(obj_span, set(), block_outside_reads_object=bo)
    else:
        bo = True if block_outside is None else block_outside
        ctx = patch_object_reads_keys(
            obj_span, allowed_keys or set(), block_outside_reads_object=bo
        )

    with ctx:
        out = model(
            **inputs,
            output_hidden_states=need_hs,
            use_cache=True,
        )
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    tok = processor.tokenizer
    score = _score_from_logits(lp0, tok, wk_answers, cf_answer, ctx, model, inputs, device)
    hs = None
    if need_hs:
        hs = torch.stack([h[0].float().cpu() for h in out.hidden_states], dim=0)
    del out
    return {"score": score, "hs": hs, "T": inputs["input_ids"].shape[1]}


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--greedy_max_steps", type=int, default=10)
    p.add_argument("--greedy_min_step", type=float, default=0.005)
    p.add_argument("--greedy_pool", type=int, default=18)
    p.add_argument("--skip_greedy", action="store_true")
    p.add_argument("--skip_residuals", action="store_true")
    p.add_argument(
        "--rank_by",
        choices=["p_wk", "obj_omc"],
        default="p_wk",
        help="Primary ranking for single-key / greedy: ΔP(WK) or object residual 1-cos",
    )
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
                        "peak": t.get("peak"),
                        "row_idx": t["row_idx"],
                        "object": t["object"],
                        "wk": t["ex"]["wk_answer"],
                        "cf": t["ex"]["cf_answer"],
                        "oro_drop": t.get("oro_drop"),
                        "bidi_drop": t.get("bidi_drop"),
                    }
                    for t in tasks
                ],
                "setting": "no_img",
                "protocol": (
                    "DUAL: residual = object→keys + outside blocked; "
                    "answer = object→keys + outside free. "
                    "Only past keys (causal). Align Δh with (h_base−h_iso)."
                ),
                "rank_by": args.rank_by,
            },
            indent=2,
        )
    )

    print(
        f"object→key addback n={len(tasks)} "
        f"objects={[t['object'] for t in tasks]} rank_by={args.rank_by}",
        flush=True,
    )
    model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"
    tok = processor.tokenizer
    nL = len(model.model.language_model.layers)
    print(f"nL={nL}", flush=True)

    need_hs = not args.skip_residuals
    t0 = time.time()
    all_summaries = []

    with (args.out_dir / "pair_results.jsonl").open("w") as fout:
        for t in tasks:
            ex = t["ex"]
            peak = t.get("peak", t.get("category", "unk"))
            obj = ex["object"]
            prompt = make_prompt(obj)
            ids = build_chat_inputs(model, processor, prompt, None, None)["input_ids"][
                0
            ].tolist()
            span = find_token_span(tok, ids, obj)
            if not span:
                raise RuntimeError(f"span missing {obj}")
            T = len(ids)
            labels = [tok.decode([ids[i]]) for i in range(T)]
            obj0 = min(span)
            # causal: object can only attend past positions
            past_keys = [i for i in range(obj0) if i not in set(span)]
            print(
                f"\n######## {peak}/{obj} T={T} span={span} past_keys={len(past_keys)} ########",
                flush=True,
            )
            print(
                "  tokens: "
                + " | ".join(f"{i}:{labels[i]!r}" for i in range(T)),
                flush=True,
            )

            base = run_forward(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, None,
                mode="baseline", need_hs=need_hs,
            )
            iso = run_forward(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, set(),
                mode="isolate", need_hs=need_hs, block_outside=True,
            )
            # answer-side isolate control: object blocked from out, but outside free
            # (= original object_reads_out mode) — prior already in object on EASY
            oro_ans = run_forward(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span, set(),
                mode="isolate", need_hs=False, block_outside=False,
            )
            # object may read all past keys + outside free ≈ near-baseline path
            all_past_ans = run_forward(
                model, processor, prompt, ex["wk_answers"], ex["cf_answer"], span,
                set(past_keys), mode="allow_keys", need_hs=need_hs, block_outside=False,
            )
            drop = base["score"]["p2_wk"] - iso["score"]["p2_wk"]
            print(
                f"  REF base={base['score']['p2_wk']:.3f} iso={iso['score']['p2_wk']:.3f} "
                f"drop={drop:+.3f} | oro_ans(out free,obj blocked)={oro_ans['score']['p2_wk']:.3f} "
                f"| all_past_ans={all_past_ans['score']['p2_wk']:.3f} "
                f"(ΔvsIso={all_past_ans['score']['p2_wk']-iso['score']['p2_wk']:+.3f})",
                flush=True,
            )
            for tag, pack, ans_flag in (
                ("baseline", base, None),
                ("isolate", iso, None),
                ("oro_ans", oro_ans, True),
                ("all_past_ans", all_past_ans, True),
            ):
                rec = {
                    "phase": "ref",
                    "peak": peak,
                    "object": obj,
                    "config": tag,
                    "p2_wk": pack["score"]["p2_wk"],
                }
                if need_hs and pack.get("hs") is not None and tag != "isolate":
                    rd = residual_deltas(
                        pack["hs"], iso["hs"], span, T - 1, hs_base=base["hs"]
                    )
                    rec["obj_final_omc"] = rd["object"]["final_omc"]
                    rec["obj_final_align"] = rd["object"].get("final_align_cos")
                    rec["obj_final_frac"] = rd["object"].get("final_frac_along")
                    rec["last_final_omc"] = rd["last"]["final_omc"]
                fout.write(json.dumps(rec) + "\n")

            # --- single past key ---
            print(
                "  --- single past-key (RES: outside blocked; ANS: outside free) ---",
                flush=True,
            )
            key_rows = []
            for ki in past_keys:
                pack_res = None
                if need_hs:
                    pack_res = run_forward(
                        model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                        span, {ki}, mode="allow_keys", need_hs=True, block_outside=True,
                    )
                pack_ans = run_forward(
                    model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                    span, {ki}, mode="allow_keys", need_hs=False, block_outside=False,
                )
                d_p = pack_ans["score"]["p2_wk"] - iso["score"]["p2_wk"]
                row = {
                    "phase": "single_key",
                    "peak": peak,
                    "object": obj,
                    "key_idx": ki,
                    "token": labels[ki],
                    "p2_wk_ans": pack_ans["score"]["p2_wk"],
                    "delta_vs_isolate": d_p,
                    "frac_of_drop": d_p / drop if drop > 1e-6 else None,
                }
                if need_hs and pack_res is not None:
                    rd = residual_deltas(
                        pack_res["hs"], iso["hs"], span, T - 1, hs_base=base["hs"]
                    )
                    row["obj_final_omc"] = rd["object"]["final_omc"]
                    row["obj_mean_omc"] = rd["object"]["mean_omc"]
                    row["obj_max_omc"] = rd["object"]["max_omc"]
                    row["obj_argmax_layer"] = rd["object"]["argmax_layer"]
                    row["obj_final_l2"] = rd["object"]["final_l2"]
                    row["obj_final_align"] = rd["object"].get("final_align_cos")
                    row["obj_final_frac"] = rd["object"].get("final_frac_along")
                    row["last_final_omc"] = rd["last"]["final_omc"]
                    row["obj_omc_layers"] = rd["object"]["one_minus_cos"]
                    row["obj_align_layers"] = rd["object"].get("align_cos")
                fout.write(json.dumps(row) + "\n")
                key_rows.append(row)
                interesting = labels[ki].strip().lower() in {
                    "what", "color", "is", "this", "look", "at", "the", "image",
                    "carefully", "you", "are", "a", "helpful", "assistant",
                } or abs(d_p) > 0.02 or (
                    need_hs and abs(row.get("obj_final_frac") or 0) > 0.05
                )
                if interesting:
                    extra = ""
                    if need_hs:
                        extra = (
                            f" Ω={row['obj_final_omc']:.3f}"
                            f" align={row.get('obj_final_align')}"
                            f" frac={row.get('obj_final_frac')}"
                        )
                    print(
                        f"    k{ki:02d} {labels[ki]!r:16s} ΔP_ans={d_p:+.3f} "
                        f"P={pack_ans['score']['p2_wk']:.3f}{extra} t={time.time()-t0:.0f}s",
                        flush=True,
                    )

            if args.rank_by == "obj_omc" and need_hs:
                key_rows.sort(key=lambda r: -abs(r.get("obj_final_frac") or r.get("obj_final_omc", 0.0)))
            else:
                key_rows.sort(key=lambda r: -r["delta_vs_isolate"])

            print("  TOP by", args.rank_by, ":", flush=True)
            for r in key_rows[:10]:
                extra = ""
                if need_hs:
                    extra = (
                        f" Ω={r.get('obj_final_omc', 0):.3f}"
                        f" align={r.get('obj_final_align')}"
                        f" frac={r.get('obj_final_frac')}"
                    )
                print(
                    f"    k{r['key_idx']:02d} {r['token']!r:16s} "
                    f"ΔP_ans={r['delta_vs_isolate']:+.3f} frac_drop={r['frac_of_drop']}{extra}",
                    flush=True,
                )

            print("  --- semantic bundles ---", flush=True)
            bundle_defs = {
                "What+color+is+this": {" What", " color", " is", " this"},
                "color": {" color"},
                "What": {" What"},
                "this": {" this"},
                "is": {" is"},
                "Look+at+the+image": {"Look", " at", " the", " image"},
                "carefully": {" carefully"},
                "system_You_are": {"You", " are", " a"},
            }
            # also try without leading space variants
            token_to_idxs: dict[str, list[int]] = {}
            for i in past_keys:
                token_to_idxs.setdefault(labels[i], []).append(i)
            for bname, toks in bundle_defs.items():
                qset: set[int] = set()
                for tlab in toks:
                    # exact + stripped variants
                    for cand in (tlab, tlab.lstrip(), " " + tlab.strip()):
                        if cand in token_to_idxs:
                            # prefer the rightmost occurrence in user prompt
                            qset.add(token_to_idxs[cand][-1])
                # filter causal
                qset = {i for i in qset if i < obj0}
                if not qset:
                    continue
                pack_ans = run_forward(
                    model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                    span, qset, mode="allow_keys", need_hs=False, block_outside=False,
                )
                d_p = pack_ans["score"]["p2_wk"] - iso["score"]["p2_wk"]
                rec = {
                    "phase": "bundle",
                    "peak": peak,
                    "object": obj,
                    "bundle": bname,
                    "set": sorted(qset),
                    "set_tokens": [labels[i] for i in sorted(qset)],
                    "p2_wk_ans": pack_ans["score"]["p2_wk"],
                    "delta_vs_isolate": d_p,
                    "frac_of_drop": d_p / drop if drop > 1e-6 else None,
                }
                if need_hs:
                    pack_res = run_forward(
                        model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                        span, qset, mode="allow_keys", need_hs=True, block_outside=True,
                    )
                    rd = residual_deltas(
                        pack_res["hs"], iso["hs"], span, T - 1, hs_base=base["hs"]
                    )
                    rec["obj_final_omc"] = rd["object"]["final_omc"]
                    rec["obj_final_align"] = rd["object"].get("final_align_cos")
                    rec["obj_final_frac"] = rd["object"].get("final_frac_along")
                fout.write(json.dumps(rec) + "\n")
                extra = ""
                if need_hs:
                    extra = (
                        f" Ω={rec.get('obj_final_omc')} "
                        f"align={rec.get('obj_final_align')} "
                        f"frac={rec.get('obj_final_frac')}"
                    )
                print(
                    f"    {bname:28s} ΔP_ans={d_p:+.3f} P={pack_ans['score']['p2_wk']:.3f} "
                    f"frac={rec['frac_of_drop']}{extra}",
                    flush=True,
                )

            greedy_path = []
            if not args.skip_greedy:
                print("  --- greedy multi-key (answer ΔP) ---", flush=True)
                pool = [r["key_idx"] for r in key_rows[: args.greedy_pool]]
                for r in key_rows:
                    if r["delta_vs_isolate"] > 0.01 and r["key_idx"] not in pool:
                        pool.append(r["key_idx"])
                for needle in (" What", " color", " is", " this", "Look", " image"):
                    for i in past_keys:
                        if labels[i] == needle and i not in pool:
                            pool.append(i)
                print(f"    greedy pool size={len(pool)}", flush=True)

                chosen: set[int] = set()
                remaining = set(pool)
                cur_metric = 0.0
                cache: dict[frozenset, dict] = {frozenset(): {"d_p": 0.0, "obj_frac": 0.0}}

                def metric(info: dict) -> float:
                    if args.rank_by == "obj_omc":
                        return abs(info.get("obj_frac") or 0.0)
                    return info["d_p"]

                for step in range(1, args.greedy_max_steps + 1):
                    if not remaining:
                        break
                    best_k, best_info = None, None
                    for ki in sorted(remaining):
                        key = frozenset(chosen | {ki})
                        if key not in cache:
                            pack_ans = run_forward(
                                model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                                span, set(key), mode="allow_keys", need_hs=False,
                                block_outside=False,
                            )
                            d_p = pack_ans["score"]["p2_wk"] - iso["score"]["p2_wk"]
                            info = {
                                "d_p": d_p,
                                "p2_wk": pack_ans["score"]["p2_wk"],
                                "obj_frac": 0.0,
                                "obj_omc": 0.0,
                            }
                            if need_hs and args.rank_by == "obj_omc":
                                pack_res = run_forward(
                                    model, processor, prompt, ex["wk_answers"],
                                    ex["cf_answer"], span, set(key), mode="allow_keys",
                                    need_hs=True, block_outside=True,
                                )
                                rd = residual_deltas(
                                    pack_res["hs"], iso["hs"], span, T - 1,
                                    hs_base=base["hs"],
                                )
                                info["obj_omc"] = rd["object"]["final_omc"]
                                info["obj_frac"] = rd["object"].get("final_frac_along", 0.0)
                            cache[key] = info
                            fout.write(
                                json.dumps(
                                    {
                                        "phase": "greedy_probe",
                                        "peak": peak,
                                        "object": obj,
                                        "step": step,
                                        "candidate": ki,
                                        "set": sorted(key),
                                        "delta_vs_isolate": d_p,
                                    }
                                )
                                + "\n"
                            )
                        info = cache[key]
                        if best_info is None or metric(info) > metric(best_info):
                            best_k, best_info = ki, info
                    assert best_k is not None and best_info is not None
                    step_gain = metric(best_info) - cur_metric
                    chosen.add(best_k)
                    remaining.discard(best_k)
                    entry = {
                        "step": step,
                        "added": best_k,
                        "added_token": labels[best_k],
                        "set": sorted(chosen),
                        "set_tokens": [labels[i] for i in sorted(chosen)],
                        "delta_vs_isolate": best_info["d_p"],
                        "p2_wk": best_info["p2_wk"],
                        "step_gain": step_gain,
                        "frac_of_drop": best_info["d_p"] / drop if drop > 1e-6 else None,
                    }
                    # residual snapshot for chosen set
                    if need_hs:
                        pack_res = run_forward(
                            model, processor, prompt, ex["wk_answers"], ex["cf_answer"],
                            span, set(chosen), mode="allow_keys", need_hs=True,
                            block_outside=True,
                        )
                        rd = residual_deltas(
                            pack_res["hs"], iso["hs"], span, T - 1, hs_base=base["hs"]
                        )
                        entry["obj_final_omc"] = rd["object"]["final_omc"]
                        entry["obj_final_align"] = rd["object"].get("final_align_cos")
                        entry["obj_final_frac"] = rd["object"].get("final_frac_along")
                    greedy_path.append(entry)
                    fout.write(
                        json.dumps(
                            {"phase": "greedy", "peak": peak, "object": obj, **entry}
                        )
                        + "\n"
                    )
                    print(
                        f"    step{step:02d} +k{best_k} {labels[best_k]!r} "
                        f"set={entry['set_tokens']} ΔP={best_info['d_p']:+.3f} "
                        f"frac={entry['frac_of_drop']} "
                        f"obj_frac={entry.get('obj_final_frac')} "
                        f"gain={step_gain:+.4f} t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    cur_metric = metric(best_info)
                    if step_gain < args.greedy_min_step:
                        print("    early stop", flush=True)
                        break

            task_sum = {
                "peak": peak,
                "object": obj,
                "row_idx": t["row_idx"],
                "T": T,
                "span": span,
                "token_labels": labels,
                "base_p2_wk": base["score"]["p2_wk"],
                "iso_p2_wk": iso["score"]["p2_wk"],
                "oro_ans_p2_wk": oro_ans["score"]["p2_wk"],
                "all_past_ans_p2_wk": all_past_ans["score"]["p2_wk"],
                "drop": drop,
                "top_keys": key_rows[:15],
                "greedy": greedy_path,
            }
            if need_hs:
                rd_base = residual_deltas(
                    base["hs"], iso["hs"], span, T - 1, hs_base=base["hs"]
                )
                task_sum["base_vs_iso_obj_omc"] = rd_base["object"]["final_omc"]
            all_summaries.append(task_sum)
            safe = obj.replace("/", "_").replace("'", "")
            (args.out_dir / f"task_{peak}_{safe}.json").write_text(
                json.dumps(task_sum, indent=2)
            )

    print("\n=== CROSS-TASK ===", flush=True)
    for s in all_summaries:
        tops = ", ".join(
            f"k{r['key_idx']}:{r['token']!r}"
            f"(ΔP={r['delta_vs_isolate']:+.2f}"
            + (f",frac={r.get('obj_final_frac')}" if r.get("obj_final_frac") is not None else "")
            + ")"
            for r in s["top_keys"][:5]
        )
        g = s["greedy"][-1] if s["greedy"] else None
        gstr = ""
        if g:
            gstr = f" | greedy ΔP={g['delta_vs_isolate']:+.2f} {g['set_tokens']}"
        print(
            f"  {s['peak']:5s} {s['object']:20s} drop={s['drop']:.2f} "
            f"oro_ans={s['oro_ans_p2_wk']:.2f} all_past={s['all_past_ans_p2_wk']:.2f} "
            f"| {tops}{gstr}",
            flush=True,
        )

    (args.out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
