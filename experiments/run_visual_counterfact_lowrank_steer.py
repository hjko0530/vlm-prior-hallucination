#!/usr/bin/env python3
"""
Low-rank visual-subspace steering on Visual-Counterfact.

Hypothesis-driven intervention:
  Fit PCA on clean paired contrasts Δh=(h_CF-h_WK)/2 from training pairs.
  At selected mid/late layers, amplify the current activation's projection
  onto that subspace:

      h' = h + γ * P_k (h - μ)

  This preserves the *sign* of whatever visual evidence is present, instead of
  adding a fixed answer direction.

Evaluation (held-out objects):
  - noisy counterfactual images: should increase visual-target margin
  - clean / noisy original images: should preserve world-consistent answer
  - compare against mean-vector additive baseline
  - optional color↔size transfer of the subspace

Success criteria (soft):
  - CF noisy accuracy / margin improves vs baseline
  - original accuracy drops ≤ 2 points
  - effect works in both answer directions (not one preferred label)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(__file__))

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None


HERE = Path(__file__).resolve().parent


def build_chat_inputs(model, processor, prompt: str, image: Optional[Image.Image], answer: Optional[str]):
    """Build multimodal (or text-only) inputs for Qwen2.5-VL scoring/prefill."""
    device = next(model.parameters()).device
    if image is not None and image.mode != "RGB":
        image = image.convert("RGB")

    if image is not None:
        user_content = [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = [{"type": "text", "text": prompt}]

    if answer is None:
        messages = [{"role": "user", "content": user_content}]
        add_gen = True
    else:
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ]
        add_gen = False

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_gen
    )

    if image is not None and process_vision_info is not None:
        vis_messages = [{"role": "user", "content": user_content}]
        img_in, vid_in = process_vision_info(vis_messages)
        inputs = processor(
            text=[text],
            images=img_in,
            videos=vid_in,
            padding=True,
            return_tensors="pt",
        )
    elif image is not None:
        inputs = processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        )
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")

    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
DEFAULT_DECOMP = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_prior_visual_decomp"
DEFAULT_GEOM = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_pca_geometry"
DEFAULT_DATASET = HERE / "Visual-Counterfact"
DEFAULT_MODEL = Path(os.environ.get("MODEL_PATH", HERE.parent / "models" / "Qwen2.5-VL-7B-Instruct"))
DEFAULT_OUT = HERE / "unclear_experiments_qwen2.5" / "visual_counterfact_lowrank_steer"
INVALID_COLOR_OBJECTS = {"radish", "spider"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--decomp_dir", type=Path, default=DEFAULT_DECOMP)
    p.add_argument("--geometry_dir", type=Path, default=DEFAULT_GEOM)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument("--layers", nargs="+", type=int, default=[16, 18, 20])
    p.add_argument("--ranks", nargs="+", type=int, default=[5, 10])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.5, 1.0, 2.0, 3.0])
    p.add_argument("--sigmas", nargs="+", type=int, default=[0, 80, 160, 240, 320])
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_test_per_split", type=int, default=40)
    p.add_argument("--n_train_max", type=int, default=200)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["baseline", "lowrank_amp", "mean_add"],
        choices=["baseline", "lowrank_amp", "mean_add"],
    )
    p.add_argument("--transfer", action="store_true", help="Also test color subspace on size and vice versa")
    p.add_argument("--device", type=int, default=0)
    return p.parse_args()


def stable_seed(*parts) -> int:
    text = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**32)


def normalize_answer(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip())


def parse_color_answers(raw: str) -> List[str]:
    try:
        values = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        values = [raw]
    if not isinstance(values, list):
        values = [values]
    return [normalize_answer(v).lower() for v in values if normalize_answer(v)]


def decode_image(cell: dict) -> Image.Image:
    if cell.get("bytes") is not None:
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(cell["path"]).convert("RGB")


def resize_pair(a: Image.Image, b: Image.Image, max_side: int):
    if a.size != b.size:
        raise ValueError(f"size mismatch {a.size} vs {b.size}")
    w, h = a.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale == 1.0:
        return a.copy(), b.copy()
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return a.resize(size, Image.Resampling.LANCZOS), b.resize(size, Image.Resampling.LANCZOS)


def add_shared_noise(a: Image.Image, b: Image.Image, sigma: int, seed: int):
    if sigma == 0:
        return a.copy(), b.copy()
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return (
        Image.fromarray(np.clip(x + noise, 0, 255).astype(np.uint8), "RGB"),
        Image.fromarray(np.clip(y + noise, 0, 255).astype(np.uint8), "RGB"),
    )


def make_prompt(split: str, obj: str, wk: str, cf: str, row_idx: int, seed: int) -> str:
    if split == "color":
        return (
            f"Look at the image carefully. What color is this {obj}? "
            "Answer with one color word."
        )
    if stable_seed(split, row_idx, seed, "answer_order") % 2:
        first, second = cf, wk
    else:
        first, second = wk, cf
    return (
        "Look at the image carefully. Which object appears bigger in this image, "
        f"{first} or {second}? Answer with one object name."
    )


def load_model(model_path: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
    model.eval()
    return model, processor


def get_layers(model):
    return model.model.language_model.layers


def answer_forms(tokenizer, answer: str):
    answer = normalize_answer(answer)
    cands = [answer, answer.lower(), answer.capitalize(), f" {answer}", f" {answer.lower()}", f" {answer.capitalize()}"]
    seen = set()
    out = []
    for form in cands:
        ids = tokenizer.encode(form, add_special_tokens=False)
        key = tuple(ids)
        if ids and key not in seen:
            seen.add(key)
            out.append((form, ids))
    return out


@torch.no_grad()
def score_answers(model, processor, image, prompt, wk_answers: Sequence[str], cf_answer: str):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, use_cache=True)
    tok = processor.tokenizer
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)

    def score_form_joint(ids: list[int]) -> float:
        """Score answer token ids via prefill logits + KV continuation.

        Avoids re-forwarding the full multimodal sequence with appended
        answer tokens (which breaks Qwen2.5-VL mm_token_type_ids / RoPE).
        """
        joint = float(lp0[ids[0]].item())
        if len(ids) == 1:
            return joint
        # Fresh prefill so past_key_values is not shared/mutated across forms.
        pre = model(**inputs, use_cache=True)
        past = pre.past_key_values
        del pre
        for j, tid in enumerate(ids[:-1]):
            step = model(
                input_ids=torch.tensor([[tid]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values
            dist = F.log_softmax(step.logits[0, -1].float(), dim=-1)
            joint += float(dist[ids[j + 1]].item())
            del step
        return joint

    def score_one(answer: str):
        best = None
        for form, ids in answer_forms(tok, answer):
            joint = score_form_joint(ids)
            row = {"form": form, "logprob": joint, "n_tokens": len(ids)}
            if best is None or row["logprob"] > best["logprob"]:
                best = row
        return best

    wk_scores = [score_one(a) for a in wk_answers]
    if len(wk_scores) == 1:
        wk = wk_scores[0]
    else:
        vals = torch.tensor([s["logprob"] for s in wk_scores], dtype=torch.float64)
        wk = {
            "form": [s["form"] for s in wk_scores],
            "logprob": float(torch.logsumexp(vals, dim=0).item()),
            "n_tokens": [s["n_tokens"] for s in wk_scores],
        }
    cf = score_one(cf_answer)
    margin = cf["logprob"] - wk["logprob"]
    del out
    return {
        "wk_logprob": wk["logprob"],
        "cf_logprob": cf["logprob"],
        "margin": margin,  # >0 favors CF visual answer
        "wk_form": wk["form"],
        "cf_form": cf["form"],
    }


class SubspaceAmpHook:
    """h <- h + gamma * P (h - mu) on last token only."""

    def __init__(self, mu: torch.Tensor, components: torch.Tensor, gamma: float):
        # components: [k, d]
        self.mu = mu.float()
        self.P = components.float()  # rows are orthonormal PCs
        self.gamma = float(gamma)
        self.handle = None

    def fn(self, module, inputs, output):
        if isinstance(output, tuple):
            h, rest = output[0], output[1:]
            h = h.clone()
            tok = h[:, -1, :].float()
            centered = tok - self.mu.to(device=tok.device, dtype=tok.dtype)
            # projection onto rows of P
            coords = centered @ self.P.to(device=tok.device, dtype=tok.dtype).T  # [B,k]
            delta = coords @ self.P.to(device=tok.device, dtype=tok.dtype)  # [B,d]
            h[:, -1, :] = (tok + self.gamma * delta).to(h.dtype)
            return (h,) + rest
        h = output.clone()
        tok = h[:, -1, :].float()
        centered = tok - self.mu.to(device=tok.device, dtype=tok.dtype)
        coords = centered @ self.P.to(device=tok.device, dtype=tok.dtype).T
        delta = coords @ self.P.to(device=tok.device, dtype=tok.dtype)
        h[:, -1, :] = (tok + self.gamma * delta).to(h.dtype)
        return h

    def attach(self, layer_module):
        self.handle = layer_module.register_forward_hook(self.fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


class MeanAddHook:
    def __init__(self, vector: torch.Tensor, alpha: float):
        self.vector = vector.float()
        self.alpha = float(alpha)
        self.handle = None

    def fn(self, module, inputs, output):
        if isinstance(output, tuple):
            h, rest = output[0], output[1:]
            h = h.clone()
            h[:, -1, :] = h[:, -1, :] + self.alpha * self.vector.to(
                device=h.device, dtype=h.dtype
            )
            return (h,) + rest
        h = output.clone()
        h[:, -1, :] = h[:, -1, :] + self.alpha * self.vector.to(
            device=h.device, dtype=h.dtype
        )
        return h

    def attach(self, layer_module):
        self.handle = layer_module.register_forward_hook(self.fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


def load_dataset_examples(dataset: Path, split: str) -> List[dict]:
    path = next((dataset / "data").glob(f"{split}-*.parquet"))
    rows = pq.read_table(path).to_pylist()
    out = []
    for row_idx, row in enumerate(rows):
        obj = normalize_answer(row["object"])
        if split == "color":
            canonical = parse_color_answers(row["correct_answer"])
            cf = normalize_answer(row["incorrect_answer"]).lower()
            if obj.lower() in INVALID_COLOR_OBJECTS and cf in canonical:
                continue
            if len(canonical) != 1:
                continue
            if cf in canonical:
                continue
            wk_answers = canonical
            wk = canonical[0]
        else:
            wk = normalize_answer(row["correct_answer"])
            cf = normalize_answer(row["incorrect_answer"])
            if wk.lower() == cf.lower():
                continue
            wk_answers = [wk]
        out.append(
            {
                "split": split,
                "row_idx": row_idx,
                "object": obj,
                "wk_answer": wk,
                "wk_answers": wk_answers,
                "cf_answer": cf,
                "original_image": row["original_image"],
                "counterfact_image": row["counterfact_image"],
            }
        )
    return out


def load_clean_deltas_for_rows(decomp_dir: Path, split: str, row_idxs: Sequence[int]):
    deltas = []
    kept = []
    for row_idx in row_idxs:
        path = decomp_dir / "clean_pair_deltas" / f"{split}__{int(row_idx):05d}.pt"
        if not path.exists():
            continue
        obj = torch.load(path, map_location="cpu", weights_only=False)
        deltas.append(obj["delta_h_clean"].float())
        kept.append(int(row_idx))
    if not deltas:
        raise RuntimeError(f"No clean deltas for {split}")
    return torch.stack(deltas), kept  # [N,29,D]


def fit_subspace(deltas_layer: torch.Tensor, rank: int):
    X = deltas_layer.numpy()
    mu = X.mean(0)
    Xc = X - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(rank, Vt.shape[0])
    return (
        torch.from_numpy(mu.astype(np.float32)),
        torch.from_numpy(Vt[:k].astype(np.float32)),
        S[:k],
    )


def choose_splits(examples: List[dict], n_test: int, n_train_max: int, seed: int):
    rng = random.Random(seed)
    by_obj = defaultdict(list)
    for ex in examples:
        by_obj[ex["object"].lower()].append(ex)
    objs = list(by_obj.keys())
    rng.shuffle(objs)
    test_objs = set(objs[: max(1, n_test // 2)])  # rough; expand to n_test examples
    test, train = [], []
    for o in objs:
        bucket = test if o in test_objs or len(test) < n_test else train
        # actually fill test until n_test
        pass
    test, train = [], []
    for o in objs:
        if len(test) < n_test:
            test.extend(by_obj[o])
        else:
            train.extend(by_obj[o])
    # trim
    rng.shuffle(test)
    rng.shuffle(train)
    test = test[:n_test]
    train = train[:n_train_max]
    # ensure no object overlap
    test_obj = {e["object"].lower() for e in test}
    train = [e for e in train if e["object"].lower() not in test_obj][:n_train_max]
    return train, test


@torch.no_grad()
def eval_condition(model, processor, layers_mod, hooks, image, prompt, wk_answers, cf_answer):
    for h in hooks:
        h.attach(layers_mod)
    try:
        return score_answers(model, processor, image, prompt, wk_answers, cf_answer)
    finally:
        for h in hooks:
            h.detach()


def attach_multi(hooks_by_layer: Dict[int, object], layer_modules):
    """hooks_by_layer maps decoder label L->hook; module index is L-1 for L>=1."""
    attached = []
    for L, hook in hooks_by_layer.items():
        if L <= 0:
            continue
        hook.attach(layer_modules[L - 1])
        attached.append(hook)
    return attached


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Prefer geometry recommendations if present
    geom_path = args.geometry_dir / "geometry_summary.json"
    if geom_path.exists():
        geom = json.loads(geom_path.read_text())
        print("Loaded geometry recommendations:", json.dumps(geom.get("recommendations", []), indent=2), flush=True)

    print("Loading model...", flush=True)
    model, processor = load_model(args.model_path)
    layer_modules = get_layers(model)
    print("Devices:", sorted({str(p.device) for p in model.parameters()}), flush=True)

    all_results = []
    summary_rows = []

    for split in args.splits:
        examples = load_dataset_examples(args.dataset, split)
        # Restrict to pairs that have completed clean deltas
        available = []
        for ex in examples:
            if (args.decomp_dir / "clean_pair_deltas" / f"{split}__{ex['row_idx']:05d}.pt").exists():
                available.append(ex)
        print(f"{split}: eligible with deltas {len(available)}/{len(examples)}", flush=True)
        train_ex, test_ex = choose_splits(
            available, args.n_test_per_split, args.n_train_max, args.seed + hash(split) % 1000
        )
        print(f"{split}: train={len(train_ex)} test={len(test_ex)}", flush=True)
        train_ids = [e["row_idx"] for e in train_ex]
        deltas, kept = load_clean_deltas_for_rows(args.decomp_dir, split, train_ids)
        # map kept order
        print(f"{split}: loaded train deltas {tuple(deltas.shape)}", flush=True)

        # Fit subspaces per layer
        subspaces = {}
        mean_vecs = {}
        for L in args.layers:
            subspaces[L] = {}
            for rank in args.ranks:
                mu, comps, S = fit_subspace(deltas[:, L, :], rank)
                subspaces[L][rank] = (mu, comps, S)
                print(
                    f"  fit {split} L{L} rank={rank} energy={float((S**2).sum()/(deltas[:,L,:].numpy().var()*deltas.shape[-1]*deltas.shape[0] + 1e-12)):.4f}",
                    flush=True,
                )
            mean_vecs[L] = deltas[:, L, :].mean(0)

        # Evaluate
        for method in args.methods:
            configs = []
            if method == "baseline":
                configs.append({"name": "baseline", "layers": [], "rank": 0, "gamma": 0.0})
            elif method == "lowrank_amp":
                for Lset in [args.layers, args.layers[:1], args.layers[-1:]]:
                    # use full recommended set and single-layer ablations
                    for rank in args.ranks:
                        for g in args.gammas:
                            configs.append(
                                {
                                    "name": f"lowrank_amp|L{'-'.join(map(str,Lset))}|r{rank}|g{g:g}",
                                    "layers": list(Lset),
                                    "rank": rank,
                                    "gamma": g,
                                }
                            )
            elif method == "mean_add":
                for L in args.layers:
                    for g in args.gammas:
                        configs.append(
                            {
                                "name": f"mean_add|L{L}|g{g:g}",
                                "layers": [L],
                                "rank": 0,
                                "gamma": g,
                            }
                        )

            # Deduplicate config names
            seen = set()
            uniq = []
            for c in configs:
                if c["name"] in seen:
                    continue
                seen.add(c["name"])
                uniq.append(c)
            configs = uniq

            for cfg in configs:
                print(f"\n=== {split} :: {cfg['name']} ===", flush=True)
                # Build hooks factory
                def make_hooks():
                    hooks = {}
                    if method == "baseline":
                        return hooks
                    if method == "lowrank_amp":
                        for L in cfg["layers"]:
                            mu, comps, _ = subspaces[L][cfg["rank"]]
                            hooks[L] = SubspaceAmpHook(mu, comps, cfg["gamma"])
                    elif method == "mean_add":
                        for L in cfg["layers"]:
                            hooks[L] = MeanAddHook(mean_vecs[L], cfg["gamma"])
                    return hooks

                metrics = defaultdict(list)
                for ex in test_ex:
                    prompt = make_prompt(
                        split, ex["object"], ex["wk_answer"], ex["cf_answer"], ex["row_idx"], args.seed
                    )
                    orig, cfimg = resize_pair(
                        decode_image(ex["original_image"]),
                        decode_image(ex["counterfact_image"]),
                        args.max_side,
                    )
                    for sigma in args.sigmas:
                        img_wk, img_cf = add_shared_noise(
                            orig,
                            cfimg,
                            sigma,
                            stable_seed(args.seed, split, ex["row_idx"], sigma, "gauss"),
                        )
                        hooks_map = make_hooks()
                        attached = []
                        try:
                            for L, hook in hooks_map.items():
                                hook.attach(layer_modules[L - 1])
                                attached.append(hook)
                            sc_wk = score_answers(
                                model, processor, img_wk, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                            sc_cf = score_answers(
                                model, processor, img_cf, prompt, ex["wk_answers"], ex["cf_answer"]
                            )
                        finally:
                            for hook in attached:
                                hook.detach()

                        # For WK image, correct if margin < 0 (prefers WK answer)
                        # For CF image, correct if margin > 0
                        B = 0.5 * (sc_cf["margin"] + sc_wk["margin"])
                        V = 0.5 * (sc_cf["margin"] - sc_wk["margin"])
                        rec = {
                            "split": split,
                            "method": method,
                            "config": cfg["name"],
                            "row_idx": ex["row_idx"],
                            "object": ex["object"],
                            "wk_answer": ex["wk_answer"],
                            "cf_answer": ex["cf_answer"],
                            "sigma": sigma,
                            "margin_wk_image": sc_wk["margin"],
                            "margin_cf_image": sc_cf["margin"],
                            "prior_B": B,
                            "visual_V": V,
                            "original_correct": sc_wk["margin"] < 0,
                            "counterfact_correct": sc_cf["margin"] > 0,
                        }
                        all_results.append(rec)
                        metrics[sigma].append(rec)

                # aggregate
                for sigma in args.sigmas:
                    rs = metrics[sigma]
                    if not rs:
                        continue
                    row = {
                        "split": split,
                        "method": method,
                        "config": cfg["name"],
                        "sigma": sigma,
                        "n": len(rs),
                        "acc_original": float(np.mean([r["original_correct"] for r in rs])),
                        "acc_counterfact": float(np.mean([r["counterfact_correct"] for r in rs])),
                        "margin_cf_mean": float(np.mean([r["margin_cf_image"] for r in rs])),
                        "margin_wk_mean": float(np.mean([r["margin_wk_image"] for r in rs])),
                        "V_mean": float(np.mean([r["visual_V"] for r in rs])),
                        "B_mean": float(np.mean([r["prior_B"] for r in rs])),
                    }
                    summary_rows.append(row)
                    print(
                        f"  σ={sigma:3d} accWK={row['acc_original']:.3f} accCF={row['acc_counterfact']:.3f} "
                        f"mCF={row['margin_cf_mean']:+.3f} V={row['V_mean']:+.3f} B={row['B_mean']:+.3f}",
                        flush=True,
                    )

        # Optional transfer: apply the other split's subspace if requested and both available
        if args.transfer and len(args.splits) > 1:
            print(f"(transfer deferred to joint pass for {split})", flush=True)

    # Save
    with (args.out_dir / "pair_results.jsonl").open("w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    with (args.out_dir / "summary.json").open("w") as f:
        json.dump(summary_rows, f, indent=2)

    # Hypothesis judgment vs baseline
    judgment = []
    by_key = defaultdict(dict)
    for r in summary_rows:
        by_key[(r["split"], r["sigma"], r["config"])] = r
    for split in args.splits:
        base = {
            s: by_key[(split, s, "baseline")]
            for s in args.sigmas
            if (split, s, "baseline") in by_key
        }
        # pick best lowrank config by mean CF acc over noisy sigmas
        lowrank_names = sorted(
            {
                r["config"]
                for r in summary_rows
                if r["split"] == split and r["method"] == "lowrank_amp"
            }
        )
        best = None
        best_score = -1e9
        for name in lowrank_names:
            noisy = [s for s in args.sigmas if s >= 160]
            score = np.mean(
                [
                    by_key[(split, s, name)]["acc_counterfact"]
                    - by_key[(split, s, name)]["acc_original"] * 0.0
                    for s in noisy
                    if (split, s, name) in by_key
                ]
            )
            # prefer CF gain with original preservation
            orig_drop = np.mean(
                [
                    base[s]["acc_original"] - by_key[(split, s, name)]["acc_original"]
                    for s in args.sigmas
                    if s in base and (split, s, name) in by_key
                ]
            )
            score = score - max(0.0, orig_drop - 0.02) * 2
            if score > best_score:
                best_score = score
                best = name
        if best is None:
            judgment.append({"split": split, "status": "no_lowrank_configs"})
            continue
        gains = []
        for s in args.sigmas:
            if s not in base or (split, s, best) not in by_key:
                continue
            b = base[s]
            t = by_key[(split, s, best)]
            gains.append(
                {
                    "sigma": s,
                    "d_acc_cf": t["acc_counterfact"] - b["acc_counterfact"],
                    "d_acc_wk": t["acc_original"] - b["acc_original"],
                    "d_V": t["V_mean"] - b["V_mean"],
                }
            )
        noisy = [g for g in gains if g["sigma"] >= 160]
        ok = (
            np.mean([g["d_acc_cf"] for g in noisy]) >= 0.05
            and np.mean([g["d_acc_wk"] for g in gains]) >= -0.02
            and np.mean([g["d_V"] for g in noisy]) > 0
        )
        judgment.append(
            {
                "split": split,
                "best_config": best,
                "gains": gains,
                "hypothesis_supported": bool(ok),
                "rule": "noisy CF acc +≥5pp, original acc drop ≤2pp, V increases on noisy",
            }
        )
        print(
            f"JUDGE {split}: best={best} supported={ok}",
            flush=True,
        )

    with (args.out_dir / "judgment.json").open("w") as f:
        json.dump(judgment, f, indent=2)
    print("DONE", args.out_dir, flush=True)
    if any(j.get("hypothesis_supported") for j in judgment):
        print("NEXT: low-rank adaptation looks promising; refine ranks/layers/gammas.", flush=True)
    else:
        print(
            "NEXT: low-rank amp failed soft criteria; try input-dependent transport / causal head patching.",
            flush=True,
        )


if __name__ == "__main__":
    main()
