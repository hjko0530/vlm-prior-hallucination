#!/usr/bin/env python3
"""Size option-order swap with joint (multi-token) answer scoring.

P(answer) = prod_t P(token_t | prompt, image, token_<t)
Each step uses full-vocab log_softmax; multi-token answers chain conditionals.

P(WK) = exp(logP_wk) / (exp(logP_wk) + exp(logP_cf))  [2-way renormalize]
Also reports first-token P2(WK) for comparison.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_easy_imstart_head_knockout import score_p_wk_from_lp  # noqa: E402
from run_visual_counterfact_isolate_vc_family_clear_high import resolve_seal_span  # noqa: E402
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
from run_visual_counterfact_prior_leak_token_addback import patch_token_reads_object  # noqa: E402

OUT_DEFAULT = (
    HERE
    / "unclear_experiments_qwen2.5"
    / "object_prior_attn_path"
    / "results"
    / "visual_counterfact_size_option_order_swap_joint"
)


def add_pixel_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(
        0.0, float(sigma), size=x.shape
    ).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def make_prompt_order(obj: str, wk: str, cf: str, *, wk_first: bool) -> str:
    first, second = (wk, cf) if wk_first else (cf, wk)
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def default_wk_first(row_idx: int, seed: int) -> bool:
    return stable_seed("size", row_idx, seed, "answer_order") % 2 == 0


def p2_from_logprobs(wk_lp: float, cf_lp: float) -> dict:
    margin = cf_lp - wk_lp
    return {
        "wk_logprob": wk_lp,
        "cf_logprob": cf_lp,
        "margin": margin,
        "p_wk": float(1.0 / (1.0 + np.exp(margin))),
        "wk_ok": wk_lp > cf_lp,
    }


@torch.no_grad()
def joint_logprob_form(model, inputs, device, ids: list[int]) -> tuple[float, list[dict]]:
    """Chain rule on full-vocab softmax: sum of log P(token_t | prefix)."""
    out = model(**inputs, use_cache=True)
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    steps = [{"token_id": ids[0], "logprob": float(lp0[ids[0]].item())}]
    joint = steps[0]["logprob"]
    if len(ids) == 1:
        del out
        return joint, steps

    pre = model(**inputs, use_cache=True)
    past = pre.past_key_values
    del pre, out
    for j, tid in enumerate(ids[:-1]):
        step = model(
            input_ids=torch.tensor([[tid]], device=device),
            past_key_values=past,
            use_cache=True,
        )
        past = step.past_key_values
        dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
        nxt = ids[j + 1]
        lp = float(dist[nxt].item())
        steps.append({"token_id": nxt, "logprob": lp})
        joint += lp
        del step
    return joint, steps


@torch.no_grad()
def score_answer_joint(model, processor, inputs, device, answer: str) -> dict:
    tok = processor.tokenizer
    best = None
    for form, ids in answer_forms(tok, answer):
        joint, steps = joint_logprob_form(model, inputs, device, ids)
        row = {
            "form": form,
            "token_ids": ids,
            "tokens": [tok.decode([i]) for i in ids],
            "logprob": joint,
            "n_tokens": len(ids),
            "steps": steps,
        }
        if best is None or row["logprob"] > best["logprob"]:
            best = row
    assert best is not None
    return best


@torch.no_grad()
def score_allowed_joint(
    model, processor, prompt, image, wk_answers, cf_answer, option_span, allowed
):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    device = next(model.parameters()).device
    with patch_token_reads_object(option_span, allowed):
        wk_rows = [score_answer_joint(model, processor, inputs, device, a) for a in wk_answers]
        if len(wk_rows) == 1:
            wk_lp = wk_rows[0]["logprob"]
            wk_best = wk_rows[0]
        else:
            vals = torch.tensor([r["logprob"] for r in wk_rows], dtype=torch.float64)
            wk_lp = float(torch.logsumexp(vals, dim=0).item())
            wk_best = max(wk_rows, key=lambda r: r["logprob"])
        cf_best = score_answer_joint(model, processor, inputs, device, cf_answer)

        out = model(**inputs, use_cache=False)
        lp1 = F.log_softmax(out.logits[0, -1].float().cpu(), dim=-1)
        p2 = score_p_wk_from_lp(lp1, processor.tokenizer, wk_answers, cf_answer)
        del out

    joint = p2_from_logprobs(wk_lp, cf_best["logprob"])
    return {
        **joint,
        "p2_wk": p2["p2_wk"],
        "p2_margin": p2["margin"],
        "wk_form": wk_best,
        "cf_form": cf_best,
    }


def eval_order(model, processor, ex, image, wk_first: bool):
    prompt = make_prompt_order(ex["object"], ex["wk_answer"], ex["cf_answer"], wk_first=wk_first)
    ids = build_chat_inputs(model, processor, prompt, image, None)["input_ids"][0].tolist()
    option_span, sealed, missing = resolve_seal_span(processor.tokenizer, ids, "size", ex)
    if missing:
        raise RuntimeError(f"missing option span {missing} row={ex['row_idx']}")
    opt_set = set(option_span)
    all_q = {i for i in range(len(ids)) if i not in opt_set}
    blind = score_allowed_joint(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], option_span, set()
    )
    all_open = score_allowed_joint(
        model, processor, prompt, image, ex["wk_answers"], ex["cf_answer"], option_span, all_q
    )
    first, second = (
        (ex["wk_answer"], ex["cf_answer"]) if wk_first else (ex["cf_answer"], ex["wk_answer"])
    )
    return {
        "wk_first": wk_first,
        "prompt": prompt,
        "first_option": first,
        "second_option": second,
        "option_span": option_span,
        "blind": blind,
        "all_open": all_open,
        "room_joint": all_open["p_wk"] - blind["p_wk"],
        "room_p2": all_open["p2_wk"] - blind["p2_wk"],
    }


def run_task(model, processor, ex, args):
    seed = stable_seed(ex["row_idx"], "size_opt_order_swap_joint", args.noise_sigma)
    cf0 = decode_image(ex["counterfact_image"])
    _, cf0 = resize_pair(cf0, cf0.copy(), args.max_side)
    image = add_pixel_gauss(cf0, args.noise_sigma, seed)

    default_first = default_wk_first(ex["row_idx"], args.seed)
    orig = eval_order(model, processor, ex, image, wk_first=default_first)
    swap = eval_order(model, processor, ex, image, wk_first=not default_first)
    return {
        "row_idx": ex["row_idx"],
        "object": ex["object"],
        "wk_answer": ex["wk_answer"],
        "cf_answer": ex["cf_answer"],
        "default_wk_first": default_first,
        "original": orig,
        "swapped": swap,
        "joint_blind_flip": swap["blind"]["p_wk"] - orig["blind"]["p_wk"],
        "joint_open_flip": swap["all_open"]["p_wk"] - orig["all_open"]["p_wk"],
        "p2_blind_flip": swap["blind"]["p2_wk"] - orig["blind"]["p2_wk"],
        "p2_open_flip": swap["all_open"]["p2_wk"] - orig["all_open"]["p2_wk"],
    }


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tasks_json", type=Path, required=True)
    p.add_argument("--noise_sigma", type=float, default=320.0)
    p.add_argument("--max_side", type=int, default=480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu_offload", action="store_true", help="Offload to CPU if GPU tight")
    p.add_argument("--cpu_only", action="store_true", help="Run entirely on CPU")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    examples = {ex["row_idx"]: ex for ex in load_dataset_examples(args.dataset, "size")}
    tasks = [examples[t["row_idx"]] for t in json.loads(args.tasks_json.read_text())]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    print(f"size order swap (joint score) n={len(tasks)} σ={args.noise_sigma}", flush=True)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    if args.cpu_only:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(args.model_path),
            torch_dtype=torch.float32,
            device_map={"": "cpu"},
            trust_remote_code=False,
        )
        processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
        model.eval()
    elif args.cpu_offload:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(args.model_path),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "8GiB", "cpu": "48GiB"},
            trust_remote_code=False,
        )
        processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
        model.eval()
    else:
        model, processor = load_model(args.model_path)
    model.config._attn_implementation = "eager"
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.config._attn_implementation = "eager"

    t0 = time.time()
    rows = []
    for ex in tasks:
        rec = run_task(model, processor, ex, args)
        rows.append(rec)
        o, s = rec["original"], rec["swapped"]
        print(f"\n######## {ex['object']} ({ex['wk_answer']} vs {ex['cf_answer']}) ########", flush=True)
        for tag, r in [("orig", o), ("swap", s)]:
            print(f"  {tag}: {r['first_option']} | {r['second_option']}", flush=True)
            print(
                f"    joint blind={r['blind']['p_wk']:.4f} open={r['all_open']['p_wk']:.4f}  "
                f"p2 blind={r['blind']['p2_wk']:.4f} open={r['all_open']['p2_wk']:.4f}",
                flush=True,
            )
            for side in ("wk_form", "cf_form"):
                for cond in ("blind", "all_open"):
                    fm = r[cond].get(side.replace("_form", "_form") if False else side)
                    if fm and fm.get("n_tokens", 1) > 1:
                        print(
                            f"    {cond} {side}: {fm['form']!r} tokens={fm['tokens']} "
                            f"logP={fm['logprob']:.3f}",
                            flush=True,
                        )
        print(
            f"  Δswap joint: blind {rec['joint_blind_flip']:+.4f} open {rec['joint_open_flip']:+.4f}  "
            f"p2: blind {rec['p2_blind_flip']:+.4f} open {rec['p2_open_flip']:+.4f}",
            flush=True,
        )

    lines = [
        "# Size option order swap — joint vs first-token P(WK)",
        "",
        "Joint: log P(ans)=Σ log P(token_t|prefix) over full vocab at each step.",
        "P(WK)=softmax(logP_wk, logP_cf). σ=320 CF noise.",
        "",
        "| Task | order | joint blind | joint open | p2 blind | p2 open | wk tokens | cf tokens |",
        "|------|-------|-------------|------------|----------|---------|-----------|-----------|",
    ]
    for rec in rows:
        for label, r in [("orig", rec["original"]), ("swap", rec["swapped"])]:
            wk = r["blind"]["wk_form"]
            cf = r["blind"]["cf_form"]
            ord_s = f"{r['first_option']} | {r['second_option']}"
            lines.append(
                f"| {rec['object']} ({label}) | {ord_s} | "
                f"{r['blind']['p_wk']:.3f} | {r['all_open']['p_wk']:.3f} | "
                f"{r['blind']['p2_wk']:.3f} | {r['all_open']['p2_wk']:.3f} | "
                f"{wk['n_tokens']} | {cf['n_tokens']} |"
            )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nDONE {args.out_dir} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
