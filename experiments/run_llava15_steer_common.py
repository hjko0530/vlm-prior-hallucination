#!/usr/bin/env python3
"""Shared LLaVA-1.5-7B helpers for Visual-CounterFact / POPE steering."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

HERE = Path(__file__).resolve().parent
DEFAULT_LLAVA = Path(str(HERE.parent / "models" / "llava-1.5-7b-hf"))
DEFAULT_DATASET = HERE / "Visual-Counterfact"


def load_llava(model_path: Path | str = DEFAULT_LLAVA, device: int = 0):
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    model = LlavaForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
    model.eval()
    return model, processor


def get_llava_layers(model):
    # Newer HF: LlavaForConditionalGeneration.model.language_model.layers (LlamaModel, 32)
    # Older HF: language_model.model.layers
    candidates = []
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        if hasattr(lm, "layers"):
            candidates.append(lm.layers)
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            candidates.append(lm.model.layers)
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "layers"):
            candidates.append(lm.layers)
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            candidates.append(lm.model.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        candidates.append(model.model.layers)
    if hasattr(model, "get_decoder"):
        dec = model.get_decoder()
        if hasattr(dec, "layers"):
            candidates.append(dec.layers)
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return layers
    raise RuntimeError(f"Cannot find LLaVA layers on {type(model)}")


def build_llava_inputs(model, processor, prompt: str, image: Image.Image, answer: Optional[str] = None):
    if image.mode != "RGB":
        image = image.convert("RGB")
    device = next(model.parameters()).device
    try:
        if answer is None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
    except Exception:
        if answer is None:
            text = f"USER: <image>\n{prompt}\nASSISTANT:"
        else:
            text = f"USER: <image>\n{prompt}\nASSISTANT: {answer}"
    inputs = processor(text=text, images=image, return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}


def normalize_answer(s: str) -> str:
    import re

    return re.sub(r"\s+", " ", str(s).strip())


def answer_forms(tokenizer, answer: str):
    answer = normalize_answer(answer)
    cands = [
        answer,
        answer.lower(),
        answer.capitalize(),
        f" {answer}",
        f" {answer.lower()}",
        f" {answer.capitalize()}",
    ]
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
def score_answers_llava(model, processor, image, prompt, wk_answers: Sequence[str], cf_answer: str):
    inputs = build_llava_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, use_cache=True)
    tok = processor.tokenizer
    device = out.logits.device
    lp0 = F.log_softmax(out.logits[0, -1].float(), dim=-1)

    def score_one(answer: str):
        best = None
        for form, ids in answer_forms(tok, answer):
            if len(ids) == 1:
                joint = float(lp0[ids[0]].item())
            else:
                ans_ids = torch.tensor([ids], device=device)
                full_ids = torch.cat([inputs["input_ids"], ans_ids], dim=1)
                attn = inputs.get("attention_mask")
                full_attn = None
                if attn is not None:
                    full_attn = torch.cat(
                        [attn, torch.ones_like(ans_ids, dtype=attn.dtype)], dim=1
                    )
                mm = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
                step = model(input_ids=full_ids, attention_mask=full_attn, **mm)
                prompt_len = inputs["input_ids"].shape[1]
                joint = 0.0
                for i, tid in enumerate(ids):
                    dist = F.log_softmax(step.logits[0, prompt_len - 1 + i].float(), dim=-1)
                    joint += float(dist[tid].item())
                del step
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
        "margin": margin,
        "wk_form": wk["form"],
        "cf_form": cf["form"],
    }


def pure_gauss_image(size_wh, sigma, seed) -> Image.Image:
    w, h = size_wh
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(h, w, 3)).astype(np.float32)
    x = np.full((h, w, 3), 127.5, dtype=np.float32) + noise
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGB")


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
