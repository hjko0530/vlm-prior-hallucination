#!/usr/bin/env python3
"""POPE: per-sample v = h_clear - h_pureGauss480, then re-infer on the clear image.

Last prompt token. Same recipe as Visual-CounterFact noise480 steer.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)

HERE = Path(__file__).resolve().parent
POPE_ROOT = Path(str(HERE.parent / "data" / "POPE" / "Full"))
OUT = HERE / "unclear_experiments_qwen2.5" / "pope_clear_minus_gauss_steer"


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")

PROMPT_SUFFIX = " Answer with a single word: yes or no."
YES_NO_FORMS = {"yes": ["Yes", "yes", "YES"], "no": ["No", "no", "NO"]}
SPLITS = ("random", "popular", "adversarial")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


@torch.no_grad()
def prefill(model, processor, image, prompt):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=True)
    return out, inputs["input_ids"].device


def last_hs(out, layers):
    # hidden_states[0]=embed, [L]=after layer L  (matches VC cache indexing)
    return {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }


@torch.no_grad()
def yes_no_from_out(model, processor, out, device) -> dict:
    tok = processor.tokenizer
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    past0 = out.past_key_values
    best = {}
    for label, forms in YES_NO_FORMS.items():
        best_row = None
        for form in forms:
            ids = tok.encode(form, add_special_tokens=False)
            if not ids:
                continue
            joint_lp = float(lp0[ids[0]].item())
            past = past0
            for j, tid in enumerate(ids[:-1]):
                step = model(
                    input_ids=torch.tensor([[tid]], device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
                joint_lp += float(dist[ids[j + 1]].item())
                past = step.past_key_values
                del step
            row = {"form": form, "logprob": joint_lp}
            if best_row is None or row["logprob"] > best_row["logprob"]:
                best_row = row
        best[label] = best_row
    lps = {k: v["logprob"] for k, v in best.items()}
    m = max(lps.values())
    exps = {k: math.exp(lps[k] - m) for k in lps}
    z = sum(exps.values())
    pred = max(best, key=lambda k: best[k]["logprob"])
    return {
        "logprob": {k: float(v["logprob"]) for k, v in best.items()},
        "tendency_yes": float(exps["yes"] / z),
        "pred": pred,
        "margin_yes_minus_no": float(lps["yes"] - lps["no"]),
    }


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=8) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def parse_yes_no(text: str):
    t = text.strip().lower()
    import re

    m = re.search(r"\b(yes|no)\b", t)
    if m:
        return m.group(1)
    if t.startswith("y"):
        return "yes"
    if t.startswith("n"):
        return "no"
    return None


def pope_metrics(rows, pred_key="pred_joint"):
    tp = fp = tn = fn = unk = 0
    for r in rows:
        label = r["label"]
        pred = r[pred_key]
        if pred not in ("yes", "no"):
            unk += 1
            continue
        if label == "yes" and pred == "yes":
            tp += 1
        elif label == "yes" and pred == "no":
            fn += 1
        elif label == "no" and pred == "no":
            tn += 1
        else:
            fp += 1
    total = tp + fp + tn + fn + unk
    scored = tp + fp + tn + fn
    acc = (tp + tn) / scored if scored else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    yes_ratio = (tp + fp) / scored if scored else 0.0
    return {
        "n": total,
        "scored": scored,
        "Acc": round(acc, 4),
        "Prec": round(prec, 4),
        "Rec": round(rec, 4),
        "F1": round(f1, 4),
        "Yes%": round(yes_ratio, 4),
        "Unk%": round(unk / total, 4) if total else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["split"], r["question_id"], r["config"]))
    return done


def load_split_rows(split: str):
    table = pq.read_table(POPE_ROOT / f"{split}-00000-of-00001.parquet")
    d = table.to_pydict()
    n = len(d["id"])
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": d["id"][i],
                "question_id": d["question_id"][i],
                "question": d["question"][i],
                "answer": str(d["answer"][i]).strip().lower(),
                "image_source": d["image_source"][i],
                "category": d["category"][i],
                "image_bytes": d["image"][i]["bytes"],
            }
        )
    return rows


def subsample_rows(rows, frac: float, seed: int, split: str):
    if frac >= 1.0:
        return rows
    rng = np.random.default_rng(stable_seed(seed, "pope_frac", split, frac))
    n_keep = max(1, int(round(len(rows) * frac)))
    idx = sorted(rng.choice(len(rows), size=n_keep, replace=False).tolist())
    return [rows[i] for i in idx]


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--layers", nargs="+", type=int, default=[19, 20])
    p.add_argument("--gammas", nargs="+", type=float, default=[1.0, 5.0])
    p.add_argument("--sigma", type=int, default=480)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--out_dir", type=Path, default=OUT)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=1.0, help="Fraction of each POPE split")
    p.add_argument("--skip_generate", action="store_true")
    p.add_argument("--skip_baseline", action="store_true", help="Only run steered configs")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    configs = []
    if not args.skip_baseline:
        configs.append({"name": "baseline", "layer": None, "gamma": 0.0})
    for L in args.layers:
        for g in args.gammas:
            configs.append({"name": f"pair_v|L{L}|g{g:g}", "layer": L, "gamma": g})
    dump(
        args.out_dir / "run_config.json",
        {
            "splits": args.splits,
            "layers": args.layers,
            "gammas": args.gammas,
            "sigma": args.sigma,
            "frac": args.frac,
            "seed": args.seed,
            "skip_baseline": args.skip_baseline,
            "prompt_suffix": PROMPT_SUFFIX,
            "vector": "h_clear - h_pure_gauss480 (per sample, last prompt token)",
        },
    )

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(
        f"resume done_keys={len(done)} frac={args.frac} configs={[c['name'] for c in configs]}",
        flush=True,
    )

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for split in args.splits:
            rows = subsample_rows(load_split_rows(split), args.frac, args.seed, split)
            print(f"\n######## POPE {split} n={len(rows)} ########", flush=True)
            for i, row in enumerate(rows):
                qid = row["question_id"]
                need = [
                    c
                    for c in configs
                    if (split, qid, c["name"]) not in done
                ]
                if not need:
                    continue
                prompt = row["question"].rstrip() + PROMPT_SUFFIX
                pil = Image.open(BytesIO(row["image_bytes"])).convert("RGB")
                w, h = pil.size
                scale = min(1.0, float(args.max_side) / max(w, h))
                if scale < 1.0:
                    pil = pil.resize(
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        Image.Resampling.LANCZOS,
                    )
                gauss = pure_gauss_image(
                    pil.size,
                    args.sigma,
                    stable_seed(args.seed, split, qid, args.sigma, "pope_gauss"),
                )

                # clear: hs + baseline score
                out_c, device = prefill(model, processor, pil, prompt)
                hs_c = last_hs(out_c, args.layers)
                yn_base = yes_no_from_out(model, processor, out_c, device)
                del out_c
                # gauss hs
                out_g, _ = prefill(model, processor, gauss, prompt)
                hs_g = last_hs(out_g, args.layers)
                del out_g

                vecs = {
                    L: (hs_c[L] - hs_g[L]).contiguous()
                    for L in args.layers
                }
                free_base = None
                if not args.skip_generate and any(c["name"] == "baseline" for c in need):
                    free_base = free_decode(model, processor, pil, prompt)

                label = row["answer"]
                for cfg in need:
                    if cfg["name"] == "baseline":
                        yn = yn_base
                        free = free_base
                    else:
                        hooks = []
                        try:
                            h = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            h.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(h)
                            out_s, device_s = prefill(model, processor, pil, prompt)
                            yn = yes_no_from_out(model, processor, out_s, device_s)
                            del out_s
                            free = (
                                None
                                if args.skip_generate
                                else free_decode(model, processor, pil, prompt)
                            )
                        finally:
                            for hk in hooks:
                                hk.detach()
                    pred_free = parse_yes_no(free) if free is not None else None
                    rec = {
                        "split": split,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "id": row["id"],
                        "question_id": qid,
                        "category": row["category"],
                        "question": row["question"],
                        "label": label,
                        "pred_joint": yn["pred"],
                        "pred_free": pred_free,
                        "correct_joint": yn["pred"] == label,
                        "correct_free": pred_free == label if pred_free is not None else None,
                        "tendency_yes": yn["tendency_yes"],
                        "margin_yes_minus_no": yn["margin_yes_minus_no"],
                        "free_text": free,
                        "vnorm": {
                            str(L): float(vecs[L].norm()) for L in args.layers
                        },
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((split, qid, cfg["name"]))
                    n_run += 1
                if (i + 1) % 20 == 0:
                    dt = time.time() - t0
                    print(
                        f"  {split} {i+1}/{len(rows)} ran_cfg={n_run} {n_run/max(dt,1):.2f} cfg/s",
                        flush=True,
                    )
                    torch.cuda.empty_cache()

    # summaries
    by = {}
    with jsonl.open() as f:
        for line in f:
            r = json.loads(line)
            by.setdefault((r["split"], r["config"]), []).append(r)
    summary = {}
    for split in args.splits:
        summary[split] = {}
        for cfg in configs:
            rs = by.get((split, cfg["name"]), [])
            if not rs:
                continue
            summary[split][cfg["name"]] = {
                "joint": pope_metrics(rs, "pred_joint"),
                "free": pope_metrics(
                    [x for x in rs if x.get("pred_free") is not None],
                    "pred_free",
                )
                if any(x.get("pred_free") is not None for x in rs)
                else None,
            }
    # overall
    summary["overall"] = {}
    for cfg in configs:
        rs = []
        for split in args.splits:
            rs.extend(by.get((split, cfg["name"]), []))
        if rs:
            summary["overall"][cfg["name"]] = {
                "joint": pope_metrics(rs, "pred_joint"),
                "free": pope_metrics(
                    [x for x in rs if x.get("pred_free") is not None], "pred_free"
                )
                if any(x.get("pred_free") is not None for x in rs)
                else None,
            }
    dump(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
