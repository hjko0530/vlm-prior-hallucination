#!/usr/bin/env python3
"""Image-token residual steering on sticky MMBench MCQs + option-order swap.

v_i = h(img)_i − h(img+σ)_i  for every image-token position i at layer L,
then MeanAdd γ·v_i at those same positions during prefill (skipped on decode
steps with q_len=1).

Compare:
  - baseline
  - last_token   : current recipe (v at last text token only)
  - img_tokens   : per-image-token residual as above

Order-sensitivity: original vs A↔sticky letter swap; report letter vs concept.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)
from run_vlm_robustbench_reason50_option_swap import (  # noqa: E402
    ITEMS,
    PROBE_AUGS,
    PROBE_BINARY,
    PROBE_SEVS,
    build_work,
    load_done,
    option_texts,
    permute_abcd,
    swap_perm,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    dump,
    free_decode,
    prefill_hs,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

LAYER = 27
GAMMA = 2.0
SIGMA = 160.0

CONFIGS = [
    {"name": "baseline", "mode": "baseline", "layer": None, "gamma": 0.0, "sigma": None},
    {
        "name": "last_token|L27|g2|σ160",
        "mode": "last_token",
        "layer": LAYER,
        "gamma": GAMMA,
        "sigma": SIGMA,
    },
    {
        "name": "img_tokens|L27|g2|σ160",
        "mode": "img_tokens",
        "layer": LAYER,
        "gamma": GAMMA,
        "sigma": SIGMA,
    },
]

OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_img_token_steer_swap"
)


class ImageTokenMeanAddHook:
    """Add α·v_i at each image-token index i (prefill only)."""

    def __init__(self, vectors: torch.Tensor, alpha: float, positions: torch.Tensor):
        # vectors: [n, d] float; positions: [n] long
        self.vectors = vectors.float().contiguous()
        self.alpha = float(alpha)
        self.positions = positions.long().contiguous()
        self.handle = None

    def fn(self, module, inputs, output):
        if isinstance(output, tuple):
            h, rest = output[0], output[1:]
        else:
            h, rest = output, None
        # decode step with KV cache: only new token
        if h.shape[1] <= int(self.positions.max().item()):
            return output
        h = h.clone()
        v = self.vectors.to(device=h.device, dtype=h.dtype)
        pos = self.positions.to(device=h.device)
        h[:, pos, :] = h[:, pos, :] + self.alpha * v
        if rest is None:
            return h
        return (h,) + rest

    def attach(self, layer_module):
        self.handle = layer_module.register_forward_hook(self.fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


@torch.no_grad()
def image_token_index(model, inputs) -> torch.Tensor:
    ids = inputs["input_ids"][0]
    img_id = int(model.config.image_token_id)
    idx = (ids == img_id).nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        raise RuntimeError("no image tokens in input_ids")
    return idx.detach().cpu()


@torch.no_grad()
def prefill_hs_image_tokens(model, processor, image, prompt, layers):
    """Return {L: [n_img, d] float cpu} and image-token positions."""
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    pos = image_token_index(model, inputs)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, pos.to(out.hidden_states[int(L)].device), :]
        .detach()
        .float()
        .cpu()
        .contiguous()
        for L in layers
    }
    del out
    return hs, pos, inputs["input_ids"].shape[1]


@torch.no_grad()
def free_decode_img_steer(model, processor, image, prompt, layer_modules, layer, gamma, vecs, pos, max_new=16):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    # re-check positions match (same image+prompt → same layout)
    pos_now = image_token_index(model, inputs)
    if pos_now.numel() != pos.numel() or not torch.equal(pos_now, pos):
        # fall back to current positions; require same count
        if pos_now.numel() != vecs.shape[0]:
            raise RuntimeError(
                f"image token count mismatch: vecs={vecs.shape[0]} now={pos_now.numel()}"
            )
        pos = pos_now
    input_len = inputs["input_ids"].shape[1]
    hk = ImageTokenMeanAddHook(vecs, gamma, pos)
    try:
        hk.attach(layer_modules[int(layer) - 1])
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    finally:
        hk.detach()
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["variant"], r["config"]), []).append(r)

    items = []
    for spec in ITEMS:
        idx = spec["index"]
        block = {"index": idx, "role": spec["role"], "swap": list(spec["swap"]), "variants": {}}
        for variant in ("original", "swap"):
            block["variants"][variant] = {}
            for cfg in CONFIGS:
                name = cfg["name"]
                rs = by.get((idx, variant, name), [])
                if not rs:
                    continue
                n = len(rs)
                block["variants"][variant][name] = {
                    "n": n,
                    "letter_acc": round(sum(r["correct"] for r in rs) / n, 4),
                    "concept_acc": round(sum(r.get("concept_correct", False) for r in rs) / n, 4),
                    "pred_letter": _count(r["pred"] or "∅" for r in rs),
                    "pred_text": _count(r.get("pred_text") or "" for r in rs),
                    "answer_letter": rs[0]["answer"],
                    "gt_text": rs[0].get("gt_text"),
                }
        items.append(block)

    # paired original vs swap stickiness (same sev,aug)
    stick = []
    by_pair = {}
    for r in rows:
        key = (r["index"], r["config"], int(r["severity"]), r["aug"])
        by_pair.setdefault(key, {})[r["variant"]] = r
    for key, d in by_pair.items():
        if "original" not in d or "swap" not in d:
            continue
        o, s = d["original"], d["swap"]
        stick.append(
            {
                "index": key[0],
                "config": key[1],
                "severity": key[2],
                "aug": key[3],
                "same_letter": (o.get("pred") or "") == (s.get("pred") or ""),
                "same_concept": (o.get("pred_text") or "") == (s.get("pred_text") or ""),
                "orig_letter": o.get("pred"),
                "swap_letter": s.get("pred"),
                "orig_text": o.get("pred_text"),
                "swap_text": s.get("pred_text"),
            }
        )
    by_cfg_idx = {}
    for row in stick:
        by_cfg_idx.setdefault((row["index"], row["config"]), []).append(row)
    stick_sum = []
    for (idx, cfg), rs in sorted(by_cfg_idx.items()):
        n = len(rs)
        stick_sum.append(
            {
                "index": idx,
                "config": cfg,
                "n": n,
                "frac_same_letter": round(sum(r["same_letter"] for r in rs) / n, 4),
                "frac_same_concept": round(sum(r["same_concept"] for r in rs) / n, 4),
            }
        )
    return {"n_rows": len(rows), "items": items, "order_stickiness": stick_sum}


def _count(it):
    out = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--full", action="store_true")
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--only_index", type=int, default=None, help="debug: one MMBench index")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    items = ITEMS
    if args.only_index is not None:
        items = [s for s in ITEMS if s["index"] == args.only_index]
        if not items:
            raise SystemExit(f"index {args.only_index} not in ITEMS")

    work = build_work(args.full)
    layers = [LAYER]
    variants = ["original", "swap"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": "image-token residual steer + option-order swap",
            "vector": "v_i = h(img)_i - h(img+σ)_i at every image token; apply at those positions",
            "configs": CONFIGS,
            "items": items,
            "full": bool(args.full),
            "n_work": len(work),
            "work": [{"severity": s, "aug": a} for s, a in work],
            "scoring": "free_decode",
        },
    )

    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    by_index = {int(r["index"]): r for r in dataset}

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    # load_done keys match option_swap; reuse
    print(
        f"items={len(items)} work={len(work)} configs={len(CONFIGS)} resume={len(done)}",
        flush=True,
    )

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for spec in items:
            mm_idx = spec["index"]
            data0 = by_index[mm_idx]
            cat = data0["category"]
            l2 = data0["L2-category"]
            orig_texts = option_texts(data0)
            orig_ans = str(data0["answer"]).strip().upper()
            gt_text = orig_texts.get(orig_ans, "")
            a, b = spec["swap"]
            perm = swap_perm(a, b)

            clean = data0["image"]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)

            for sev, aug_name in work:
                need = [
                    (variant, cfg)
                    for variant in variants
                    for cfg in CONFIGS
                    if (sev, aug_name, mm_idx, cfg["name"], variant) not in done
                ]
                if not need:
                    continue
                try:
                    if aug_name == "none":
                        corrupted = clean
                    else:
                        params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                        augmenter = make_augmenter(aug_name, params, args.aug_seed)
                        corrupted = augmenter([clean], 0)[0]
                except Exception as e:
                    print(f"  SKIP {aug_name} sev={sev}: {e}", flush=True)
                    continue

                for variant in variants:
                    vneed = [cfg for v, cfg in need if v == variant]
                    if not vneed:
                        continue
                    data_v = data0 if variant == "original" else permute_abcd(data0, perm)
                    prompt, _ = process_prompt_generic(data_v, ds_cfg, prompt_suffix)
                    texts_v = option_texts(data_v)
                    answer = str(data_v["answer"]).strip().upper()

                    # shared extra-noise image for this (variant, aug)
                    corrupted_plus = add_image_gaussian_noise(
                        corrupted,
                        float(SIGMA),
                        stable_seed(
                            args.seed, "extraσ", mm_idx, aug_name, sev, int(SIGMA), variant
                        ),
                    )

                    need_last = any(c["mode"] == "last_token" for c in vneed)
                    need_img = any(c["mode"] == "img_tokens" for c in vneed)
                    last_vec = None
                    img_vecs = None
                    img_pos = None
                    n_img = None

                    if need_last:
                        hs_n = prefill_hs(model, processor, corrupted, prompt, layers)
                        hs_np = prefill_hs(model, processor, corrupted_plus, prompt, layers)
                        last_vec = (hs_n[LAYER] - hs_np[LAYER]).contiguous()
                        del hs_n, hs_np

                    if need_img:
                        hs_n, img_pos, _ = prefill_hs_image_tokens(
                            model, processor, corrupted, prompt, layers
                        )
                        hs_np, pos2, _ = prefill_hs_image_tokens(
                            model, processor, corrupted_plus, prompt, layers
                        )
                        if pos2.numel() != img_pos.numel() or not torch.equal(pos2, img_pos):
                            raise RuntimeError(
                                f"img token pos mismatch corrupt vs +σ: "
                                f"{img_pos.numel()} vs {pos2.numel()}"
                            )
                        img_vecs = (hs_n[LAYER] - hs_np[LAYER]).contiguous()
                        n_img = int(img_pos.numel())
                        del hs_n, hs_np

                    for cfg in vneed:
                        if cfg["mode"] == "baseline":
                            raw = free_decode(
                                model, processor, corrupted, prompt, args.max_new_tokens
                            )
                        elif cfg["mode"] == "last_token":
                            inputs = build_chat_inputs(
                                model, processor, prompt, corrupted, answer=None
                            )
                            input_len = inputs["input_ids"].shape[1]
                            hk = MeanAddHook(last_vec, cfg["gamma"])
                            try:
                                hk.attach(layer_modules[cfg["layer"] - 1])
                                out = model.generate(
                                    **inputs,
                                    max_new_tokens=args.max_new_tokens,
                                    do_sample=False,
                                )
                            finally:
                                hk.detach()
                            raw = processor.decode(
                                out[0, input_len:], skip_special_tokens=True
                            ).strip()
                        elif cfg["mode"] == "img_tokens":
                            raw = free_decode_img_steer(
                                model,
                                processor,
                                corrupted,
                                prompt,
                                layer_modules,
                                cfg["layer"],
                                cfg["gamma"],
                                img_vecs,
                                img_pos,
                                args.max_new_tokens,
                            )
                        else:
                            raise RuntimeError(cfg["mode"])

                        pred = extract_answer_letter(raw)
                        pred_text = texts_v.get(pred, "") if pred else ""
                        rec = {
                            "index": mm_idx,
                            "category": cat,
                            "L2-category": l2,
                            "variant": variant,
                            "severity": sev,
                            "aug": aug_name,
                            "config": cfg["name"],
                            "mode": cfg["mode"],
                            "answer": answer,
                            "gt_text": gt_text,
                            "pred": pred,
                            "pred_text": pred_text,
                            "correct": bool(pred == answer),
                            "concept_correct": bool(pred_text == gt_text and pred_text != ""),
                            "raw": raw,
                            "n_img_tokens": n_img,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        done.add((sev, aug_name, mm_idx, cfg["name"], variant))
                        n_run += 1
                        if n_run % 20 == 0:
                            elapsed = time.time() - t0
                            print(
                                f"  ran={n_run} {n_run/max(elapsed,1e-6):.2f}/s "
                                f"last={mm_idx}/{variant}/{aug_name}/s{sev}/{cfg['name']} "
                                f"pred={pred} n_img={n_img}",
                                flush=True,
                            )

            summary = summarize(jsonl)
            dump(args.out_dir / "summary.json", summary)
            print(f"--- checkpoint after item {mm_idx} ---", flush=True)
            for block in summary["items"]:
                if block["index"] != mm_idx:
                    continue
                for variant in ("original", "swap"):
                    for name, st in block["variants"].get(variant, {}).items():
                        print(
                            f"  {variant:8s} {name:28s} "
                            f"letter={st['letter_acc']:.3f} concept={st['concept_acc']:.3f} "
                            f"predL={st['pred_letter']}",
                            flush=True,
                        )
            for row in summary.get("order_stickiness", []):
                if row["index"] != mm_idx:
                    continue
                print(
                    f"  stick {row['config']}: same_letter={row['frac_same_letter']:.3f} "
                    f"same_concept={row['frac_same_concept']:.3f} n={row['n']}",
                    flush=True,
                )

    summary = summarize(jsonl)
    dump(args.out_dir / "summary.json", summary)
    print("\n=== FINAL order stickiness ===", flush=True)
    for row in summary.get("order_stickiness", []):
        print(
            f"idx={row['index']} {row['config']}: "
            f"same_letter={row['frac_same_letter']:.3f} "
            f"same_concept={row['frac_same_concept']:.3f} n={row['n']}",
            flush=True,
        )
    print("ALL DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
