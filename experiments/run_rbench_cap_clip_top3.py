#!/usr/bin/env python3
"""R-Bench CAP: baseline ref/dis + top-3 MCQ steers on dis, scored with CLIPScore.

Top-3 from mcq_flips_top5.json (net=+2):
  L28 γ1.0 σ80, L28 γ1.5 σ160, L30 γ1.0 σ80

CLIPScore (Hessel et al.): 2.5 * max(cos(clear_ref_img, text), 0) with CLIP ViT-B/32.

All captions are scored against the *clear reference image* only:
  - baseline_ref:  caption(ref)      vs ref_img
  - baseline_dis:  caption(dis)      vs ref_img
  - top3 steers:   caption(dis+steer) vs ref_img
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_visual_counterfact_lowrank_steer import MeanAddHook, get_layers, stable_seed  # noqa: E402

DEFAULT_DATA = HERE.parent / "benchmarks" / "R-Bench" / "All.parquet"
DEFAULT_MODEL = HERE.parent / "Qwen2.5-VL-3B-Instruct"
DEFAULT_CLIP = "openai/clip-vit-base-patch32"
DEFAULT_OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_3b_rbench_cap_clip_top3")
)
TOP3 = [
    {"name": "dis_m_disσ|L28|g1.0|σ80", "layer": 28, "gamma": 1.0, "sigma": 80.0},
    {"name": "dis_m_disσ|L28|g1.5|σ160", "layer": 28, "gamma": 1.5, "sigma": 160.0},
    {"name": "dis_m_disσ|L30|g1.0|σ80", "layer": 30, "gamma": 1.0, "sigma": 80.0},
]
CAP_PROMPT = (
    "Please describe this image in general. Directly provide the description, "
    "do not include prefix like 'This image depicts'"
)
CLIP_W = 2.5


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def bytes_to_pil(obj) -> Image.Image:
    b = obj["bytes"] if isinstance(obj, dict) else obj
    return Image.open(io.BytesIO(b)).convert("RGB")


def add_image_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(int(seed)).normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB")


@torch.no_grad()
def free_decode(model, processor, image, prompt: str, max_new_tokens: int) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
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


@torch.no_grad()
def prefill_hs(model, processor, image, prompt, layers: list[int]):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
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
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = {
        int(L): out.hidden_states[int(L)][0, -1, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out
    return hs


class ClipScorer:
    def __init__(self, model_id: str, device: torch.device):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def score(self, image: Image.Image, text: str) -> float:
        text = (text or "").strip() or " "
        # CLIP text max length 77
        inputs = self.processor(
            text=[text[:300]],
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        img = F.normalize(out.image_embeds, dim=-1)
        txt = F.normalize(out.text_embeds, dim=-1)
        cos = float((img * txt).sum(dim=-1).item())
        return float(CLIP_W * max(cos, 0.0))


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["i"], r["config"]))
    return done


def summarize(jsonl: Path, out_dir: Path):
    rows = [json.loads(l) for l in jsonl.open() if l.strip()]
    by_cfg = defaultdict(list)
    by_cfg_str = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_cfg[r["config"]].append(r)
        by_cfg_str[r["config"]][int(r["strength"])].append(r)

    summary = {"n_rows": len(rows), "clip_model": DEFAULT_CLIP, "clip_w": CLIP_W, "by_config": {}}
    for cfg, xs in sorted(by_cfg.items()):
        # Prefer clip_vs_ref; fall back to clip_score for older rows
        def score_of(x):
            if "clip_vs_ref" in x:
                return float(x["clip_vs_ref"])
            return float(x.get("clip_score", x.get("clip_vs_shown", 0.0)))

        vsref = [score_of(x) for x in xs]
        summary["by_config"][cfg] = {
            "n": len(xs),
            "clip_vs_clear_ref_mean": sum(vsref) / len(vsref),
            "by_strength": {
                f"s{s}": {
                    "n": len(v),
                    "clip_vs_clear_ref_mean": sum(score_of(x) for x in v) / len(v),
                }
                for s, v in sorted(by_cfg_str[cfg].items())
            },
        }
    base_ref = summary["by_config"].get("baseline_ref", {})
    base_dis = summary["by_config"].get("baseline_dis", {})
    for cfg, st in summary["by_config"].items():
        if cfg.startswith("baseline"):
            continue
        if base_dis:
            st["delta_vs_baseline_dis"] = (
                st["clip_vs_clear_ref_mean"] - base_dis["clip_vs_clear_ref_mean"]
            )
        if base_ref:
            st["delta_vs_baseline_ref"] = (
                st["clip_vs_clear_ref_mean"] - base_ref["clip_vs_clear_ref_mean"]
            )
    dump(out_dir / "summary.json", summary)
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--clip_model", type=str, default=DEFAULT_CLIP)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--sample_ratio", type=float, default=1.0)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--analyze_only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pair_results.jsonl"

    configs = [
        {"name": "baseline_ref", "recipe": "baseline", "image": "ref", "layer": None, "gamma": None, "sigma": None},
        {"name": "baseline_dis", "recipe": "baseline", "image": "dis", "layer": None, "gamma": None, "sigma": None},
    ]
    for t in TOP3:
        configs.append({**t, "recipe": "dis_m_disσ", "image": "dis"})

    if args.analyze_only:
        print(json.dumps(summarize(jsonl, out_dir), indent=2))
        return

    print(f"Loading {args.data}", flush=True)
    table = pq.read_table(str(args.data))
    types = [table.column("type")[i].as_py() for i in range(table.num_rows)]
    idxs = [i for i, t in enumerate(types) if t == "CAP"]
    if abs(args.sample_ratio - 1.0) > 1e-9:
        rng = np.random.default_rng(args.sample_seed)
        k = max(1, int(round(args.sample_ratio * len(idxs))))
        idxs = sorted(int(x) for x in rng.choice(idxs, size=min(k, len(idxs)), replace=False))

    dump(
        out_dir / "run_config.json",
        {
            "model": str(args.model_path),
            "clip": args.clip_model,
            "n_cap": len(idxs),
            "configs": configs,
            "protocol": "steer: v=h(dis)-h(dis+N(0,σ)) on dis; CLIPScore w=2.5",
        },
    )
    print(f"CAP n={len(idxs)} n_configs={len(configs)}", flush=True)

    done = load_done(jsonl)
    print(f"resume done={len(done)} / {len(idxs) * len(configs)}", flush=True)

    print("Loading Qwen2.5-VL-3B...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()
    layer_modules = get_layers(model)
    layers_needed = sorted({c["layer"] for c in configs if c["layer"] is not None})

    print("Loading CLIP...", flush=True)
    clip = ClipScorer(args.clip_model, device=torch.device("cuda:0"))

    t0 = time.time()
    ran = 0
    with jsonl.open("a") as fout:
        for j, i in enumerate(idxs):
            row = {c: table.column(c)[i].as_py() for c in table.column_names}
            ref = bytes_to_pil(row["ref_image"])
            dis = bytes_to_pil(row["dis_image"])
            pending = [c for c in configs if (i, c["name"]) not in done]
            if not pending:
                continue

            need_steer = any(c["recipe"] != "baseline" for c in pending)
            hs_dis = prefill_hs(model, processor, dis, CAP_PROMPT, layers_needed) if need_steer else None
            hs_by_sigma = {}
            for s in sorted({c["sigma"] for c in pending if c["sigma"] is not None}):
                noisy = add_image_gaussian_noise(
                    dis, s, stable_seed(args.sample_seed, "rbench_cap_extraσ", i, int(s))
                )
                hs_by_sigma[s] = prefill_hs(model, processor, noisy, CAP_PROMPT, layers_needed)

            for cfg in pending:
                name = cfg["name"]
                img = ref if cfg["image"] == "ref" else dis
                try:
                    if cfg["recipe"] == "baseline":
                        text = free_decode(model, processor, img, CAP_PROMPT, args.max_new_tokens)
                    else:
                        v = hs_dis[cfg["layer"]] - hs_by_sigma[cfg["sigma"]][cfg["layer"]]
                        hk = MeanAddHook(v, cfg["gamma"])
                        hk.attach(layer_modules[cfg["layer"] - 1])
                        try:
                            text = free_decode(model, processor, dis, CAP_PROMPT, args.max_new_tokens)
                        finally:
                            hk.detach()
                except Exception as e:
                    print(f"ERR i={i} {name}: {e}", flush=True)
                    text = ""

                # Always score caption against the clear reference image
                clip_vs_clear_ref = clip.score(ref, text)
                rec = {
                    "i": i,
                    "name": row["name"],
                    "type": "CAP",
                    "strength": int(row["strength"]),
                    "distortion": int(row["distortion"]),
                    "config": name,
                    "recipe": cfg["recipe"],
                    "layer": cfg["layer"],
                    "gamma": cfg["gamma"],
                    "sigma": cfg["sigma"],
                    "image_kind": cfg["image"],
                    "response": text[:500],
                    "clip_vs_ref": clip_vs_clear_ref,  # alias
                    "clip_vs_clear_ref": clip_vs_clear_ref,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((i, name))
                ran += 1

            if (j + 1) % 10 == 0 or j == 0:
                rate = ran / max(time.time() - t0, 1e-6)
                left = len(idxs) * len(configs) - len(done)
                eta = left / rate / 3600 if rate > 0 else float("inf")
                print(
                    f"  j={j+1}/{len(idxs)} ran={ran} done={len(done)} "
                    f"{rate:.2f} cfg/s ETA={eta:.2f}h",
                    flush=True,
                )
            if (j + 1) % 50 == 0:
                try:
                    summarize(jsonl, out_dir)
                except Exception as e:
                    print("summarize warn", e, flush=True)

    summary = summarize(jsonl, out_dir)
    print("DONE", out_dir, flush=True)
    for cfg, st in summary["by_config"].items():
        print(
            f"  {cfg}: CLIP(caption, clear_ref)={st['clip_vs_clear_ref_mean']:.4f} n={st['n']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
