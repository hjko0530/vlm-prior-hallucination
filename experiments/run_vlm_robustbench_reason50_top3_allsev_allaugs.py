#!/usr/bin/env python3
"""Eval top-3 reasoning noisy_m_noisyσ recipes across sev1-5 and all VRB augs.

Samples: same 50 reasoning MMBench items (seed=7).
Vector: v = h(noisy)-h(noisy+σ), free-decode on corrupted image.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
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
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

NOISE_AUGS = ["gaussian_noise", "shot_noise", "speckle_noise", "salt_pepper"]
BINARY_AUGS = sorted(vr_aug.BINARY_AUGMENTATIONS)
REASONING_CATS = {
    "function_reasoning",
    "physical_property_reasoning",
    "identity_reasoning",
    "future_prediction",
}
REASONING_L2 = {"attribute_reasoning", "relation_reasoning"}

FAMILY = {
    "noise": NOISE_AUGS,
    "blur": ["gaussian_blur", "motion_blur", "defocus_blur", "zoom_blur", "glass_blur"],
    "weather": ["fog", "frost", "snow", "rain", "spatter"],
    "digital": ["jpeg_compression", "pixelate", "elastic_transform"],
    "geometric": ["rotate", "shear", "affine", "perspective_transform"],
    "color": [
        "brightness", "brightness_up", "contrast", "contrast_up",
        "saturation", "saturation_up", "hue_shift", "gamma", "gamma_up", "color_jitter",
    ],
    "occlusion": ["random_occlusion", "grid_mask", "center_occlusion"],
    "quality": ["downsample", "upsample", "posterize", "solarize", "sharpen"],
    "vlm_specific": ["text_overlay", "watermark", "add_border"],
    "binary": BINARY_AUGS,
}

# Free-decode verified top-3 on reasoning n50 search
DEFAULT_STEERS = [
    {"name": "noisy_m_noisyσ|L27|g2|σ160", "layer": 27, "gamma": 2.0, "sigma": 160.0},
    {"name": "noisy_m_noisyσ|L26|g1.5|σ160", "layer": 26, "gamma": 1.5, "sigma": 160.0},
    {"name": "noisy_m_noisyσ|L26|g2|σ160", "layer": 26, "gamma": 2.0, "sigma": 160.0},
]
OUT_DEFAULT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_reason50_top3_allsev_allaugs"
)


def is_reasoning(row) -> bool:
    return row["category"] in REASONING_CATS or row["L2-category"] in REASONING_L2


def aug_family(name: str) -> str:
    for fam, augs in FAMILY.items():
        if name in augs:
            return fam
    return "other"


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(
        np.float32
    )
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def resize_max(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return pil
    return pil.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((int(r["severity"]), r["aug"], int(r["index"]), r["config"]))
    return done


@torch.no_grad()
def prefill_hs(model, processor, image, prompt, layers):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out
    return hs


@torch.no_grad()
def free_decode(model, processor, image, prompt, max_new_tokens=16) -> str:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def select_reasoning_idxs(dataset, n, sample_seed):
    from collections import defaultdict

    reason_idxs = [i for i, r in enumerate(dataset) if is_reasoning(r)]
    rng = np.random.default_rng(sample_seed)
    by_l2 = defaultdict(list)
    for i in reason_idxs:
        by_l2[dataset[i]["L2-category"]].append(i)
    idxs = []
    for members in by_l2.values():
        k = max(1, int(round(len(members) / len(reason_idxs) * n)))
        k = min(k, len(members))
        idxs.extend(rng.choice(members, size=k, replace=False).tolist())
    idxs = sorted(set(idxs))
    if len(idxs) > n:
        idxs = sorted(rng.choice(idxs, size=n, replace=False).tolist())
    while len(idxs) < n:
        extra = [i for i in reason_idxs if i not in idxs]
        idxs.append(int(rng.choice(extra)))
        idxs = sorted(set(idxs))
    return idxs[:n]


def summarize(jsonl: Path, configs, augs, severities) -> dict:
    by = {}
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by.setdefault((int(r["severity"]), r["aug"], r["config"]), []).append(r)

    def pack(rs):
        acc = float(np.mean([r["correct"] for r in rs]))
        return {"n": len(rs), "acc": round(acc, 4), "correct": int(sum(r["correct"] for r in rs))}

    out = {
        "overall": {},
        "by_family": {},
        "by_aug": {},
        "by_severity": {str(s): {} for s in severities},
        "delta_vs_baseline": {},
        "delta_by_family": {},
        "delta_by_aug": {},
        "delta_by_severity": {},
    }
    fam_map = {a: aug_family(a) for a in augs}

    for cfg in configs:
        name = cfg["name"]
        all_rs = []
        for sev in list(severities) + [0]:
            for a in augs:
                all_rs.extend(by.get((sev, a, name), []))
        if all_rs:
            out["overall"][name] = pack(all_rs)

    for a in augs:
        out["by_aug"][a] = {}
        for cfg in configs:
            name = cfg["name"]
            rs = []
            for sev in list(severities) + [0]:
                rs.extend(by.get((sev, a, name), []))
            if rs:
                out["by_aug"][a][name] = pack(rs)

    for fam in sorted(set(fam_map.values())):
        out["by_family"][fam] = {}
        fam_augs = [a for a in augs if fam_map[a] == fam]
        for cfg in configs:
            name = cfg["name"]
            rs = []
            for a in fam_augs:
                for sev in list(severities) + [0]:
                    rs.extend(by.get((sev, a, name), []))
            if rs:
                out["by_family"][fam][name] = pack(rs)

    for sev in severities:
        for cfg in configs:
            name = cfg["name"]
            rs = []
            for a in augs:
                if a in BINARY_AUGS:
                    continue
                rs.extend(by.get((sev, a, name), []))
            if rs:
                out["by_severity"][str(sev)][name] = pack(rs)

    base = out["overall"].get("baseline", {}).get("acc")
    if base is None:
        return out
    for cfg in configs:
        name = cfg["name"]
        if name == "baseline" or name not in out["overall"]:
            continue
        row = out["overall"][name]
        out["delta_vs_baseline"][name] = {
            "delta_acc": round(row["acc"] - base, 4),
            "baseline_acc": base,
            "steered_acc": row["acc"],
            "correct_delta": row["correct"] - out["overall"]["baseline"]["correct"],
        }
        out["delta_by_family"][name] = {}
        for fam, d in out["by_family"].items():
            b, s = d.get("baseline"), d.get(name)
            if b and s:
                out["delta_by_family"][name][fam] = {
                    "delta_acc": round(s["acc"] - b["acc"], 4),
                    "baseline_acc": b["acc"],
                    "steered_acc": s["acc"],
                    "n": s["n"],
                }
        out["delta_by_aug"][name] = {}
        for a, d in out["by_aug"].items():
            b, s = d.get("baseline"), d.get(name)
            if b and s:
                out["delta_by_aug"][name][a] = {
                    "delta_acc": round(s["acc"] - b["acc"], 4),
                    "baseline_acc": b["acc"],
                    "steered_acc": s["acc"],
                    "family": fam_map.get(a, "other"),
                    "n": s["n"],
                }
        out["delta_by_severity"][name] = {}
        for sev, d in out["by_severity"].items():
            b, s = d.get("baseline"), d.get(name)
            if b and s:
                out["delta_by_severity"][name][sev] = {
                    "delta_acc": round(s["acc"] - b["acc"], 4),
                    "baseline_acc": b["acc"],
                    "steered_acc": s["acc"],
                }
    if out["delta_vs_baseline"]:
        best = max(
            out["delta_vs_baseline"].items(),
            key=lambda kv: (kv[1]["delta_acc"], kv[1]["steered_acc"]),
        )
        out["best"] = {"config": best[0], **best[1]}
    return out


def main():
    import argparse
    from collections import Counter

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--sample_seed", type=int, default=7)
    p.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--aug_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--no_binary", action="store_true")
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    severity_augs = NOISE_AUGS + sorted(
        a for a in vr_aug.SEVERITY_PARAMS if a not in NOISE_AUGS
    )
    binary_augs = [] if args.no_binary else BINARY_AUGS
    all_augs = severity_augs + [a for a in binary_augs if a not in severity_augs]
    severities = list(args.severities)
    steers = DEFAULT_STEERS
    layers = sorted({s["layer"] for s in steers})
    configs = [{"name": "baseline", "layer": None, "gamma": 0.0, "sigma": None}] + steers

    work = [(sev, a) for a in severity_augs for sev in severities]
    work += [(0, a) for a in binary_augs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "pair_results.jsonl"

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    dump(
        args.out_dir / "run_config.json",
        {
            "protocol": "top3 noisy_m_noisyσ on reasoning50; all sev + all augs",
            "steers": steers,
            "severities": severities,
            "n_severity_augs": len(severity_augs),
            "binary_augs": binary_augs,
            "n_work": len(work),
            "n": args.n,
            "sample_seed": args.sample_seed,
            "scoring": "free_decode",
        },
    )

    print("Loading MMBench reasoning subset...", flush=True)
    dataset = load_dataset("lmms-lab/MMBench", "en", split="dev")
    idxs = select_reasoning_idxs(dataset, args.n, args.sample_seed)
    meta = [
        {
            "ds_i": i,
            "index": int(dataset[i]["index"]),
            "category": dataset[i]["category"],
            "l2": dataset[i]["L2-category"],
        }
        for i in idxs
    ]
    dump(args.out_dir / "sample_ids.json", meta)
    print(
        f"n={len(idxs)} work={len(work)} configs={[c['name'] for c in configs]} "
        f"l2={dict(Counter(m['l2'] for m in meta))}",
        flush=True,
    )

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    done = load_done(jsonl)
    print(f"resume done_keys={len(done)}", flush=True)

    # unique sigmas needed
    sigmas = sorted({float(s["sigma"]) for s in steers})

    t0 = time.time()
    n_run = 0
    with jsonl.open("a") as fout:
        for j, di in enumerate(idxs):
            data = dataset[int(di)]
            mm_idx = int(data["index"])
            cat = data["category"]
            l2 = data["L2-category"]
            need_any = any(
                (sev, aug, mm_idx, cfg["name"]) not in done
                for sev, aug in work
                for cfg in configs
            )
            if not need_any:
                continue

            prompt, images = process_prompt_generic(data, ds_cfg, prompt_suffix)
            clean = images[0]
            if not isinstance(clean, Image.Image):
                clean = Image.open(clean).convert("RGB")
            else:
                clean = clean.convert("RGB")
            clean = resize_max(clean, args.max_side)
            answer = str(data["answer"]).strip().upper()

            for sev, aug_name in work:
                need = [
                    c
                    for c in configs
                    if (sev, aug_name, mm_idx, c["name"]) not in done
                ]
                if not need:
                    continue
                try:
                    params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                    augmenter = make_augmenter(aug_name, params, args.aug_seed)
                    corrupted = augmenter([clean], j)[0]
                except Exception as e:
                    print(f"  SKIP {aug_name} sev={sev}: {e}", flush=True)
                    continue

                hs_n = prefill_hs(model, processor, corrupted, prompt, layers)
                vecs_by_sigma = {}
                for sigma in sigmas:
                    corrupted_plus = add_image_gaussian_noise(
                        corrupted,
                        sigma,
                        stable_seed(
                            args.seed, "extraσ", mm_idx, aug_name, sev, int(sigma)
                        ),
                    )
                    hs_np = prefill_hs(model, processor, corrupted_plus, prompt, layers)
                    vecs_by_sigma[sigma] = {
                        L: (hs_n[L] - hs_np[L]).contiguous() for L in layers
                    }
                    del hs_np

                for cfg in need:
                    if cfg["name"] == "baseline":
                        text = free_decode(
                            model, processor, corrupted, prompt, args.max_new_tokens
                        )
                    else:
                        hooks = []
                        try:
                            vecs = vecs_by_sigma[float(cfg["sigma"])]
                            hk = MeanAddHook(vecs[cfg["layer"]], cfg["gamma"])
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            hooks.append(hk)
                            text = free_decode(
                                model, processor, corrupted, prompt, args.max_new_tokens
                            )
                        finally:
                            for h in hooks:
                                h.detach()
                    pred = extract_answer_letter(text)
                    rec = {
                        "sample_i": j,
                        "index": mm_idx,
                        "aug": aug_name,
                        "family": aug_family(aug_name),
                        "severity": sev,
                        "sigma_extra": cfg.get("sigma"),
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "gamma": cfg["gamma"],
                        "category": cat,
                        "l2": l2,
                        "answer": answer,
                        "pred": pred,
                        "correct": bool(pred) and pred == answer,
                        "response": text,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done.add((sev, aug_name, mm_idx, cfg["name"]))
                    n_run += 1

                del hs_n, vecs_by_sigma
                torch.cuda.empty_cache()

            if (j + 1) % 1 == 0 or j == 0:
                dt = time.time() - t0
                print(
                    f"  sample {j+1}/{len(idxs)} ran={n_run} {n_run/max(dt,1):.2f} cfg/s",
                    flush=True,
                )
                dump(
                    args.out_dir / "summary.json",
                    summarize(jsonl, configs, all_augs, severities),
                )

    summary = summarize(jsonl, configs, all_augs, severities)
    dump(args.out_dir / "summary.json", summary)
    # ranked families for best config
    if summary.get("best"):
        best = summary["best"]["config"]
        fam = sorted(
            summary["delta_by_family"].get(best, {}).items(),
            key=lambda kv: -kv[1]["delta_acc"],
        )
        dump(args.out_dir / "ranked_family_best.json", fam)
        print("BEST", summary["best"], flush=True)
        print("FAMILY Δ:", json.dumps(fam, indent=2), flush=True)
    print(json.dumps(summary.get("overall"), indent=2), flush=True)
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
