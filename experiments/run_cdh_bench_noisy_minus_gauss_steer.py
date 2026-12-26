#!/usr/bin/env python3
"""CDH-Bench + Visual-Counterfact-style last-token steering.

Protocol (same as VC noisy−gauss):
  noisy = image + N(0, σ)
  pure  = mid-gray + N(0, σ_pure=480)
  v     = h_last(noisy | prompt) − h_last(pure | prompt)   at layer L
  decode on noisy with MeanAddHook(v, γ) at last token, layer L

Default: L=27, γ=2.0, σ=160 on Qwen2.5-VL-7B.
Tasks: direct QA (yes/no) and multiple choice.
Sides: commonsense + counterfactual images per pair.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    MeanAddHook,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)

CDH_ROOT = Path(os.environ.get("CDH_ROOT", HERE.parent / "data" / "CDH-Bench"))
OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_noisy_minus_gauss_L27_g2_s160"

LAYER = 27
GAMMA = 2.0
SIGMA = 160.0
SIGMA_PURE = 480.0
MAX_SIDE = 768


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def add_gauss(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img.copy()
    x = np.asarray(img, dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def pure_gauss_image(size_wh, sigma: float, seed: int) -> Image.Image:
    w, h = size_wh
    noise = np.random.default_rng(seed).normal(0.0, float(sigma), size=(h, w, 3)).astype(
        np.float32
    )
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


def image_path(images_root: Path, subcategory: str, pair_id: str, side: str) -> Path:
    sub = subcategory.replace(" ", "_").replace("/", "_")
    pid = pair_id.replace(" ", "_")
    name = "counterfactual.png" if side == "counterfactual" else "commonsense.png"
    return images_root / sub / pid / name


def build_prompt(item: dict, task: str) -> str:
    if task == "qa":
        q = item["direct_qa"]["question"]
        return f"{q}\nAnswer with yes or no."
    opts = "\n".join(item["multiple_choice"]["options"])
    q = item["multiple_choice"]["question"]
    return f"{q}\n{opts}\nAnswer with a single letter (A, B, C, or D)."


def get_gt(item: dict, task: str, side: str) -> str:
    if task == "qa":
        return str(item["direct_qa"][f"{side}_gt"]).strip().lower()
    return str(item["multiple_choice"][f"{side}_gt"]).strip().upper()


def extract_yes_no(text: str) -> str | None:
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    words = t.split()
    if not words:
        return None
    if words[0] in ("yes", "y", "true"):
        return "yes"
    if words[0] in ("no", "n", "false"):
        return "no"
    if "yes" in words:
        return "yes"
    if "no" in words:
        return "no"
    return None


def extract_letter(text: str) -> str | None:
    t = (text or "").strip().upper()
    m = re.search(r"^([A-D])(?:[\.\)\s]|$)", t)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-D])\b", t)
    return m.group(1) if m else None


def score(pred_raw: str, gt: str, task: str) -> tuple[str | None, bool]:
    if task == "qa":
        pred = extract_yes_no(pred_raw)
        return pred, bool(pred) and pred == gt
    pred = extract_letter(pred_raw)
    return pred, bool(pred) and pred == gt


@torch.no_grad()
def prefill_last_hs(model, processor, image, prompt, layer: int) -> torch.Tensor:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[int(layer)][0, -1, :].detach().float().cpu().contiguous()
    del out
    return h


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=16) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add(
                (
                    r["pair_id"],
                    r["side"],
                    r["task"],
                    r["config"],
                    int(r.get("sigma", SIGMA)),
                )
            )
    return done


def summarize(jsonl: Path) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    def metrics(subset):
        if not subset:
            return None
        # pair-level: need both sides for CCR
        by_pair = {}
        for r in subset:
            by_pair.setdefault(r["pair_id"], {})[r["side"]] = r
        cs = [r for r in subset if r["side"] == "commonsense"]
        cf = [r for r in subset if r["side"] == "counterfactual"]
        cs_acc = float(np.mean([r["correct"] for r in cs])) if cs else float("nan")
        cf_acc = float(np.mean([r["correct"] for r in cf])) if cf else float("nan")
        both = 0
        n_pairs = 0
        for pid, d in by_pair.items():
            if "commonsense" in d and "counterfactual" in d:
                n_pairs += 1
                if d["commonsense"]["correct"] and d["counterfactual"]["correct"]:
                    both += 1
        ccr = both / n_pairs if n_pairs else float("nan")
        return {
            "n": len(subset),
            "n_cs": len(cs),
            "n_cf": len(cf),
            "n_pairs": n_pairs,
            "cs_acc": round(cs_acc, 4),
            "cf_acc": round(cf_acc, 4),
            "gap_cs_minus_cf": round(cs_acc - cf_acc, 4),
            "ccr": round(ccr, 4),
            "overall_acc": round(float(np.mean([r["correct"] for r in subset])), 4),
        }

    out = {"by_config_task": {}, "by_config_task_category": {}, "overall": {}}
    configs = sorted({r["config"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    for cfg in configs:
        for task in tasks:
            sub = [r for r in rows if r["config"] == cfg and r["task"] == task]
            out["by_config_task"][f"{cfg}|{task}"] = metrics(sub)
            for cat in sorted({r["category"] for r in sub}):
                subc = [r for r in sub if r["category"] == cat]
                out["by_config_task_category"][f"{cfg}|{task}|{cat}"] = metrics(subc)
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--layer", type=int, default=LAYER)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--sigma_pure", type=float, default=SIGMA_PURE)
    p.add_argument("--tasks", nargs="+", default=["qa", "mc"])
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="debug: first N pairs")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    data_path = args.cdh_root / "data" / "benchmark.jsonl"
    images_root = args.cdh_root / "data" / "images"
    items = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    steer_name = f"noisy_v|L{args.layer}|g{args.gamma:g}|σ{int(args.sigma)}"
    configs = [
        "baseline_clear",
        f"baseline_noisy|σ{int(args.sigma)}",
        steer_name,
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "v = h(img+σ) − h(pureGauss σ_pure); MeanAdd last-token at L; "
                    "decode on noisy image (VC recipe)"
                ),
                "model": str(args.model_path),
                "layer": args.layer,
                "gamma": args.gamma,
                "sigma": args.sigma,
                "sigma_pure": args.sigma_pure,
                "tasks": args.tasks,
                "n_pairs": len(items),
                "configs": configs,
            },
            indent=2,
        )
    )

    print(
        f"CDH-Bench n={len(items)} L={args.layer} g={args.gamma} σ={args.sigma} "
        f"σ_pure={args.sigma_pure} tasks={args.tasks}",
        flush=True,
    )
    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    n_layers = len(layer_modules)
    if args.layer < 1 or args.layer > n_layers:
        raise RuntimeError(f"layer {args.layer} out of range 1..{n_layers}")

    done = load_done(jsonl)
    print(f"resume done={len(done)}", flush=True)

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for i, item in enumerate(items):
            pair_id = item["pair_id"]
            for task in args.tasks:
                prompt = build_prompt(item, task)
                for side in ("commonsense", "counterfactual"):
                    gt = get_gt(item, task, side)
                    need = [
                        c
                        for c in configs
                        if (pair_id, side, task, c, int(args.sigma)) not in done
                    ]
                    if not need:
                        continue

                    img_path = image_path(
                        images_root, item["subcategory"], pair_id, side
                    )
                    clean = resize_max(
                        Image.open(img_path).convert("RGB"), args.max_side
                    )
                    noisy = add_gauss(
                        clean,
                        args.sigma,
                        stable_seed(args.seed, "cdh", pair_id, side, task, "noisy"),
                    )
                    pure = pure_gauss_image(
                        noisy.size,
                        args.sigma_pure,
                        stable_seed(args.seed, "cdh", pair_id, side, task, "pure"),
                    )

                    # HS for steering vector (always on noisy vs pure, same prompt)
                    need_steer = any(c == steer_name for c in need)
                    vec = None
                    if need_steer or any(c.startswith("baseline_noisy") for c in need):
                        if need_steer:
                            h_n = prefill_last_hs(
                                model, processor, noisy, prompt, args.layer
                            )
                            h_p = prefill_last_hs(
                                model, processor, pure, prompt, args.layer
                            )
                            vec = (h_n - h_p).contiguous()

                    for cfg in need:
                        if cfg == "baseline_clear":
                            text = free_decode(
                                model,
                                processor,
                                clean,
                                prompt,
                                args.max_new_tokens,
                            )
                            img_used = "clear"
                        elif cfg.startswith("baseline_noisy"):
                            text = free_decode(
                                model,
                                processor,
                                noisy,
                                prompt,
                                args.max_new_tokens,
                            )
                            img_used = "noisy"
                        else:
                            hooks = []
                            try:
                                hk = MeanAddHook(vec, args.gamma)
                                hk.attach(layer_modules[args.layer - 1])
                                hooks.append(hk)
                                text = free_decode(
                                    model,
                                    processor,
                                    noisy,
                                    prompt,
                                    args.max_new_tokens,
                                )
                            finally:
                                for h in hooks:
                                    h.detach()
                            img_used = "noisy"

                        pred, ok = score(text, gt, task)
                        rec = {
                            "pair_id": pair_id,
                            "pair_name": item.get("pair_name"),
                            "category": item["category"],
                            "subcategory": item["subcategory"],
                            "side": side,
                            "task": task,
                            "config": cfg,
                            "layer": args.layer if cfg == steer_name else None,
                            "gamma": args.gamma if cfg == steer_name else 0.0,
                            "sigma": int(args.sigma),
                            "sigma_pure": int(args.sigma_pure),
                            "image_used": img_used,
                            "gt": gt,
                            "pred": pred,
                            "correct": ok,
                            "response": text,
                            "vnorm": float(vec.norm()) if vec is not None else None,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done.add((pair_id, side, task, cfg, int(args.sigma)))
                        n_run += 1

                    if vec is not None:
                        del vec
                    torch.cuda.empty_cache()

            if (i + 1) % 10 == 0 or i == 0:
                dt = time.time() - t0
                summary = summarize(jsonl)
                (args.out_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2)
                )
                print(
                    f"pair {i+1}/{len(items)} ran={n_run} {n_run/max(dt,1):.2f}/s",
                    flush=True,
                )
                # quick peek
                for k in [
                    f"baseline_clear|mc",
                    f"baseline_noisy|σ{int(args.sigma)}|mc",
                    f"{steer_name}|mc",
                ]:
                    m = summary["by_config_task"].get(k)
                    if m:
                        print(
                            f"  {k}: CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
                            f"gap={m['gap_cs_minus_cf']:+.3f} CCR={m['ccr']:.3f}",
                            flush=True,
                        )

    summary = summarize(jsonl)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL ===", flush=True)
    for k, m in sorted(summary["by_config_task"].items()):
        if m:
            print(
                f"{k:55s} CS={m['cs_acc']:.3f} CF={m['cf_acc']:.3f} "
                f"gap={m['gap_cs_minus_cf']:+.3f} CCR={m['ccr']:.3f} "
                f"acc={m['overall_acc']:.3f} n={m['n']}",
                flush=True,
            )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
