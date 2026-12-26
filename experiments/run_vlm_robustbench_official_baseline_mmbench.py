#!/usr/bin/env python3
"""Official VLM-RobustBench MMBench baseline: clear + all corrupt settings.

Protocol (matches README reproducibility):
  - Dataset: MMBench en/dev
  - Sample: 20% stratified by category, seed=42
  - Settings: clear (none) + 42 augs × sev {1,3,5} + 7 binary
  - Decode: greedy free-decode; score via extract_answer_letter

Runs one model per process. Resume-safe via pair_results.jsonl keys
(aug, severity, index).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
VRB_CODE = HERE.parent / "benchmarks" / "vlm_robustbench" / "code"
sys.path.insert(0, str(VRB_CODE))

import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import (  # noqa: E402
    DATASET_CONFIGS,
    apply_sampling,
    make_augmenter,
    process_prompt_generic,
)

OUT_ROOT = Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
OFFICIAL_SEVS = [1, 3, 5]
FAMILIES = {
    "noise": ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"],
    "weather": ["snow", "frost", "fog", "rain", "spatter"],
    "color": [
        "brightness", "brightness_up", "contrast", "contrast_up", "saturation",
        "saturation_up", "hue_shift", "gamma", "gamma_up", "color_jitter",
        "solarize", "posterize", "sharpen",
    ],
    "geometric": [
        "rotate", "shear", "affine", "perspective_transform", "elastic_transform",
        "flip_h", "flip_v",
    ],
    "occlusion": ["center_occlusion", "random_occlusion", "grid_mask", "add_border"],
    "resolution": ["downsample", "upsample", "pixelate", "jpeg_compression"],
    "overlay": ["text_overlay", "watermark"],
    "binary_photo": ["grayscale", "invert", "channel_swap", "equalize", "autocontrast"],
}
AUG2FAM = {a: f for f, xs in FAMILIES.items() for a in xs}

REASON = {
    "function_reasoning",
    "future_prediction",
    "identity_reasoning",
    "physical_property_reasoning",
}
TEXT = {"ocr", "structuralized_imagetext_understanding"}


def bucket(cat: str) -> str:
    if cat in REASON:
        return "reasoning"
    if cat in TEXT:
        return "text"
    return "visual"


def build_settings(include_no_image: bool):
    settings = [("none", None)]  # clear
    for aug in sorted(vr_aug.SEVERITY_PARAMS.keys()):
        for sev in OFFICIAL_SEVS:
            settings.append((aug, sev))
    for aug in sorted(vr_aug.BINARY_AUGMENTATIONS):
        settings.append((aug, 0))
    if include_no_image:
        settings.append(("no_image", None))
    return settings


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sev = r.get("severity")
            sev = None if sev is None else int(sev)
            done.add((r["aug"], sev, int(r["index"])))
    return done


def load_model(model_path: Path, family: str):
    if family == "qwen25":
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
        )
    elif family == "qwen3":
        from transformers import Qwen3VLForConditionalGeneration

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
        )
    else:
        raise ValueError(family)
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
    model.eval()
    return model, processor


@torch.no_grad()
def free_decode(model, processor, image, prompt: str, max_new_tokens: int, family: str) -> str:
    if image is None:
        # text-only / no_image
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    if family == "qwen3":
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        inputs = inputs.to(model.device)
    else:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: (
                v.to(model.device).to(torch.bfloat16)
                if torch.is_tensor(v) and v.dtype.is_floating_point
                else v.to(model.device)
                if torch.is_tensor(v)
                else v
            )
            for k, v in inputs.items()
        }
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(gen, skip_special_tokens=True).strip()


def apply_setting(clear_img: Image.Image, aug: str, sev, aug_seed: int, sample_idx: int):
    if aug == "none":
        return clear_img
    if aug == "no_image":
        return None
    params = {}
    if sev is not None and sev > 0:
        params["severity"] = int(sev)
    augmenter = make_augmenter(aug, params, aug_seed)
    outs = augmenter([clear_img], sample_idx)
    img = outs[0]
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return img.convert("RGB")


def rate(xs):
    return (sum(xs) / len(xs)) if xs else None


def analyze(jsonl: Path, out_dir: Path):
    rows = []
    with jsonl.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return

    clear = [r for r in rows if r["aug"] == "none"]
    corrupt = [r for r in rows if r["aug"] != "none"]
    clear_by_idx = {int(r["index"]): r for r in clear}

    summary = {
        "n_rows": len(rows),
        "n_clear": len(clear),
        "n_corrupt": len(corrupt),
        "clear_acc": rate([r["correct"] for r in clear]),
        "corrupt_acc_overall": rate([r["correct"] for r in corrupt]),
    }

    # paired degeneration where clear exists
    paired = []
    for r in corrupt:
        c = clear_by_idx.get(int(r["index"]))
        if c is None:
            continue
        paired.append(
            {
                **r,
                "clear_correct": bool(c["correct"]),
                "degen": bool(c["correct"]) and (not r["correct"]),
                "delta_correct": int(r["correct"]) - int(c["correct"]),
            }
        )

    def group_stats(keyfn):
        g = defaultdict(list)
        for r in paired:
            g[keyfn(r)].append(r)
        out = []
        for k, xs in g.items():
            clear_acc = rate([r["clear_correct"] for r in xs])
            corr_acc = rate([r["correct"] for r in xs])
            out.append(
                {
                    "key": k if not isinstance(k, tuple) else {"aug": k[0], "severity": k[1]},
                    "n": len(xs),
                    "clear_acc": round(clear_acc, 4) if clear_acc is not None else None,
                    "corrupt_acc": round(corr_acc, 4) if corr_acc is not None else None,
                    "delta_acc": round(corr_acc - clear_acc, 4)
                    if clear_acc is not None and corr_acc is not None
                    else None,
                    "degen_rate": round(rate([r["degen"] for r in xs]), 4),
                }
            )
        out.sort(key=lambda d: (d["delta_acc"] if d["delta_acc"] is not None else 0, -d["n"]))
        return out

    summary["by_aug_sev"] = group_stats(lambda r: (r["aug"], r.get("severity")))
    summary["by_family"] = group_stats(lambda r: AUG2FAM.get(r["aug"], "other"))
    summary["by_severity"] = group_stats(lambda r: r.get("severity"))
    summary["by_category"] = group_stats(lambda r: r["category"])
    summary["by_bucket"] = group_stats(lambda r: bucket(r["category"]))
    summary["by_category_family"] = group_stats(
        lambda r: (r["category"], AUG2FAM.get(r["aug"], "other"))
    )
    summary["worst_aug_sev"] = summary["by_aug_sev"][:20]
    summary["worst_category"] = summary["by_category"][:20]
    summary["worst_category_family"] = summary["by_category_family"][:30]

    dump(out_dir / "summary_degeneration.json", summary)

    # compact ranked tables
    dump(
        out_dir / "ranked_degen_by_aug_sev.json",
        summary["by_aug_sev"],
    )
    dump(out_dir / "ranked_degen_by_category.json", summary["by_category"])
    dump(out_dir / "ranked_degen_by_family.json", summary["by_family"])
    return summary


def select_per_category(dataset, per_cat: int, sample_seed: int):
    """Pick up to `per_cat` samples from each fine category (seeded)."""
    import random
    from collections import defaultdict

    by_cat = defaultdict(list)
    for i in range(len(dataset)):
        by_cat[dataset[i]["category"]].append(i)
    rng = random.Random(int(sample_seed))
    idxs = []
    for cat in sorted(by_cat):
        members = list(by_cat[cat])
        rng.shuffle(members)
        take = members[: min(per_cat, len(members))]
        idxs.extend(take)
        if len(members) < per_cat:
            print(f"WARN: category {cat} only has {len(members)} < {per_cat}", flush=True)
    idxs.sort()
    return dataset.select(idxs)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model_family",
        choices=["qwen25", "qwen3"],
        required=True,
    )
    p.add_argument("--model_path", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--sample_ratio", type=float, default=None,
                   help="If set, use official stratified ratio sampling.")
    p.add_argument("--per_category", type=int, default=None,
                   help="If set, sample this many images from EACH fine category.")
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--include_no_image", action="store_true")
    p.add_argument("--analyze_only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    # silence CUDA allocator warmup crashes seen on shared A4500 hosts
    try:
        import torch.cuda.memory as _m

        _m.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass

    defaults = {
        "qwen25": HERE.parent / "Qwen2.5-VL-7B-Instruct",
        "qwen3": HERE.parent / "Qwen3-VL-8B-Instruct",
    }
    model_path = args.model_path or defaults[args.model_family]
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.per_category:
        out_dir = OUT_ROOT / f"{args.model_family}_mmbench_baseline_bal{args.per_category}_sev135"
    elif args.sample_ratio:
        pct = int(round(float(args.sample_ratio) * 100))
        out_dir = OUT_ROOT / f"{args.model_family}_mmbench_official_baseline_{pct}pct"
    else:
        raise SystemExit("Provide --per_category or --sample_ratio (or --out_dir)")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pair_results.jsonl"

    settings = build_settings(args.include_no_image)
    print(
        f"model={args.model_family} path={model_path}\n"
        f"out={out_dir}\nsettings={len(settings)} "
        f"(clear + {len(vr_aug.SEVERITY_PARAMS)}×{OFFICIAL_SEVS} + "
        f"{len(vr_aug.BINARY_AUGMENTATIONS)} binary"
        f"{' + no_image' if args.include_no_image else ''})",
        flush=True,
    )

    if args.analyze_only:
        summary = analyze(jsonl, out_dir)
        print("clear_acc", summary.get("clear_acc"), "corrupt", summary.get("corrupt_acc_overall"))
        print("worst augs", summary.get("worst_aug_sev", [])[:5])
        return

    if not args.per_category and not args.sample_ratio:
        raise SystemExit("Need --per_category or --sample_ratio")

    ds_cfg = DATASET_CONFIGS["mmbench"]
    print("Loading MMBench...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    if args.per_category:
        dataset = select_per_category(dataset, args.per_category, args.sample_seed)
    else:
        dataset = apply_sampling(
            dataset,
            sample_ratio=args.sample_ratio,
            stratified=True,
            stratify_field="category",
            seed=args.sample_seed,
        )
    n = len(dataset)
    print(f"n_samples={n} settings={len(settings)} total_evals={n * len(settings)}", flush=True)

    sample_meta = []
    for i in range(n):
        row = dataset[i]
        sample_meta.append(
            {
                "index": int(row["index"]),
                "category": row["category"],
                "l2": row["L2-category"],
                "bucket": bucket(row["category"]),
            }
        )
    dump(out_dir / "sample_ids.json", sample_meta)
    dump(
        out_dir / "run_config.json",
        {
            "protocol": "VRB MMBench baseline clear + all augs × sev{1,3,5} (+ binary)",
            "model_family": args.model_family,
            "model_path": str(model_path),
            "sample_ratio": args.sample_ratio,
            "per_category": args.per_category,
            "sample_seed": args.sample_seed,
            "aug_seed": args.aug_seed,
            "severities": OFFICIAL_SEVS,
            "n_settings": len(settings),
            "n_samples": n,
            "n_evals": n * len(settings),
            "max_new_tokens": args.max_new_tokens,
            "include_no_image": args.include_no_image,
            "category_counts": dict(Counter(m["category"] for m in sample_meta)),
            "bucket_counts": dict(Counter(m["bucket"] for m in sample_meta)),
        },
    )

    done = load_done(jsonl)
    print(f"resume done={len(done)} / {n * len(settings)}", flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(model_path, args.model_family)

    prompt_suffix = yaml.safe_load((VRB_CODE / "prompts.yaml").read_text())["direct"]["standard"]

    t0 = time.time()
    ran = 0
    last_report = t0

    with jsonl.open("a") as fout:
        for s_i, (aug, sev) in enumerate(settings):
            setting_done = sum(
                1 for m in sample_meta if (aug, sev, int(m["index"])) in done
            )
            if setting_done >= n:
                print(f"[{s_i+1}/{len(settings)}] skip {aug} sev={sev} (done)", flush=True)
                continue
            print(
                f"[{s_i+1}/{len(settings)}] {aug} sev={sev} remaining={n - setting_done}",
                flush=True,
            )
            for i in range(n):
                data = dataset[i]
                mm_idx = int(data["index"])
                key = (aug, sev, mm_idx)
                if key in done:
                    continue
                prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
                clear = images[0].convert("RGB")
                img = apply_setting(clear, aug, sev, args.aug_seed, i)
                try:
                    text = free_decode(
                        model, processor, img, prompt, args.max_new_tokens, args.model_family
                    )
                except Exception as e:
                    print(f"ERR idx={mm_idx} {aug} sev={sev}: {e}", flush=True)
                    text = ""
                pred = extract_answer_letter(text) if text else ""
                gt = str(data["answer"]).strip().upper()[:1]
                correct = bool(pred) and pred.upper()[:1] == gt
                rec = {
                    "index": mm_idx,
                    "sample_i": i,
                    "aug": aug,
                    "severity": sev,
                    "family": AUG2FAM.get(aug, "clear" if aug == "none" else "other"),
                    "category": data["category"],
                    "l2": data["L2-category"],
                    "bucket": bucket(data["category"]),
                    "answer": gt,
                    "pred": pred,
                    "response": text,
                    "correct": correct,
                    "config": "clear" if aug == "none" else "corrupt",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add(key)
                ran += 1
                now = time.time()
                if ran % 50 == 0 or (now - last_report) > 60:
                    rate_s = ran / max(now - t0, 1e-6)
                    left = n * len(settings) - len(done)
                    eta_h = (left / rate_s) / 3600 if rate_s > 0 else float("inf")
                    print(
                        f"  ran={ran} done={len(done)}/{n*len(settings)} "
                        f"{rate_s:.2f} eval/s ETA={eta_h:.1f}h",
                        flush=True,
                    )
                    last_report = now

            # refresh analysis after each setting
            try:
                analyze(jsonl, out_dir)
            except Exception as e:
                print(f"analyze warn: {e}", flush=True)

    summary = analyze(jsonl, out_dir)
    print(
        "DONE",
        out_dir,
        "clear_acc",
        summary.get("clear_acc"),
        "corrupt_acc",
        summary.get("corrupt_acc_overall"),
        flush=True,
    )


if __name__ == "__main__":
    main()
