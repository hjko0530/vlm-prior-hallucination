#!/usr/bin/env python3
"""Extract v at 'creatures' token and MeanAdd back at that same position.

Compares baseline / last-token L27 / creatures→creatures at L18 and L27,
on original + A↔D swap for MMBench item 3001964.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from run_visual_counterfact_lowrank_steer import (  # noqa: E402
    DEFAULT_MODEL,
    build_chat_inputs,
    get_layers,
    load_model,
    stable_seed,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    resize_max,
)
import aug as vr_aug  # noqa: E402
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, make_augmenter, process_prompt_generic  # noqa: E402

INDEX = 3001964
GT_TEXT = "Competitive relationships"
SIGMA = 160.0
GAMMA = 2.0
OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_mmbench_item48_steer_creatures")
)

# recipe layer N -> layers[N-1]; analysis L18 = recipe 19
STEERS = [
    {"name": "baseline", "layer": None, "pos": None, "gamma": 0.0},
    {
        "name": "last→last|L27|g2",
        "layer": 27,
        "pos": "last",
        "gamma": GAMMA,
    },
    {
        "name": "creatures→creatures|L18|g2",
        "layer": 19,
        "pos": "creatures",
        "gamma": GAMMA,
    },
    {
        "name": "creatures→creatures|L27|g2",
        "layer": 27,
        "pos": "creatures",
        "gamma": GAMMA,
    },
]

PROBE = [
    (0, "none"),
    (1, "frost"),
    (3, "frost"),
    (5, "frost"),
    (1, "fog"),
    (3, "fog"),
    (5, "fog"),
    (1, "gaussian_noise"),
    (3, "gaussian_noise"),
    (5, "gaussian_noise"),
    (1, "salt_pepper"),
    (3, "salt_pepper"),
    (5, "salt_pepper"),
    (1, "random_occlusion"),
    (3, "random_occlusion"),
    (5, "random_occlusion"),
    (1, "hue_shift"),
    (3, "hue_shift"),
    (5, "hue_shift"),
    (1, "brightness_up"),
    (3, "brightness_up"),
    (5, "brightness_up"),
    (1, "motion_blur"),
    (3, "motion_blur"),
    (5, "motion_blur"),
    (0, "invert"),
    (0, "flip_h"),
]


class PosMeanAddHook:
    """Add α·v at a fixed sequence index (prefill only; skipped when q_len=1)."""

    def __init__(self, vector: torch.Tensor, alpha: float, pos: int):
        self.vector = vector.float()
        self.alpha = float(alpha)
        self.pos = int(pos)
        self.handle = None

    def fn(self, module, inputs, output):
        if isinstance(output, tuple):
            h, rest = output[0], output[1:]
            if h.shape[1] <= self.pos:
                return output
            h = h.clone()
            h[:, self.pos, :] = h[:, self.pos, :] + self.alpha * self.vector.to(
                device=h.device, dtype=h.dtype
            )
            return (h,) + rest
        if output.shape[1] <= self.pos:
            return output
        h = output.clone()
        h[:, self.pos, :] = h[:, self.pos, :] + self.alpha * self.vector.to(
            device=h.device, dtype=h.dtype
        )
        return h

    def attach(self, layer_module):
        self.handle = layer_module.register_forward_hook(self.fn)

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


def find_creatures_pos(tokenizer, input_ids: torch.Tensor) -> int:
    labels = [
        tokenizer.decode([int(t)], skip_special_tokens=False).replace(" ", "·")
        for t in input_ids.tolist()
    ]
    # prefer token ending with creatures (e.g. "·creatures" / "creatures")
    for i, lab in enumerate(labels):
        if lab.endswith("creatures") or lab.endswith("Ġcreatures"):
            return i
    # fallback: decode windows
    for i in range(len(labels)):
        if "creatures" in tokenizer.decode(input_ids[max(0, i - 1) : i + 1].tolist()):
            return i
    raise RuntimeError(f"creatures token not found in {labels[-40:]}")


def permute_abcd(data: dict, a: str, b: str) -> dict:
    texts = {L: data.get(L) for L in "ABCD"}
    new = dict(data)
    new[a], new[b] = texts[b], texts[a]
    old = str(data["answer"]).strip().upper()
    if old == a:
        new["answer"] = b
    elif old == b:
        new["answer"] = a
    return new


def option_texts(data: dict) -> dict[str, str]:
    out = {}
    for L in "ABCD":
        v = data.get(L, "")
        if v is not None and str(v).lower() not in ("nan", "none", ""):
            out[L] = str(v)
    return out


@torch.no_grad()
def hs_at_pos(model, processor, image, prompt, layers, pos: int | str):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    # hidden_states[0]=embed, [k]=after layer k-1; recipe layer L -> index L
    seq = inputs["input_ids"].shape[1]
    idx = seq - 1 if pos == "last" else int(pos)
    hs = {
        int(L): out.hidden_states[int(L)][0, idx, :].detach().float().cpu().contiguous()
        for L in layers
    }
    del out
    return hs, inputs


@torch.no_grad()
def free_decode_steered(model, processor, image, prompt, layer_modules, cfg, vec, pos_idx, max_new=16):
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    input_len = inputs["input_ids"].shape[1]
    if cfg["name"] == "baseline":
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()

    L = int(cfg["layer"])
    if cfg["pos"] == "last":
        # match original MeanAddHook: always last of current length (prefill last = prompt end)
        pos = input_len - 1
    else:
        pos = int(pos_idx)
    hk = PosMeanAddHook(vec, cfg["gamma"], pos)
    try:
        hk.attach(layer_modules[L - 1])
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    finally:
        hk.detach()
    return processor.decode(out[0, input_len:], skip_special_tokens=True).strip()


def main():
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    OUT.mkdir(parents=True, exist_ok=True)

    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    print("Loading data...", flush=True)
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    data0 = next(r for r in ds if int(r["index"]) == INDEX)
    clean = resize_max(data0["image"].convert("RGB"), 768)
    data_swap = permute_abcd(data0, "A", "D")

    print("Loading model...", flush=True)
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)
    layers_needed = sorted({s["layer"] for s in STEERS if s["layer"]})
    tok = processor.tokenizer

    rows = []
    jsonl = OUT / "pair_results.jsonl"
    with jsonl.open("w") as fout:
        for variant, data in [("original", data0), ("swap", data_swap)]:
            texts = option_texts(data)
            answer = str(data["answer"]).strip().upper()
            prompt, _ = process_prompt_generic(data, ds_cfg, prompt_suffix)

            # locate creatures on clean prompt once
            probe_in = build_chat_inputs(model, processor, prompt, clean, answer=None)
            creatures_pos = find_creatures_pos(tok, probe_in["input_ids"][0])
            print(
                f"\n=== {variant} GT={answer} creatures_pos={creatures_pos} "
                f"tok={tok.decode([int(probe_in['input_ids'][0, creatures_pos])])!r} ===",
                flush=True,
            )

            for sev, aug_name in PROBE:
                if aug_name == "none":
                    corrupted = clean
                else:
                    params = {} if sev == 0 else vr_aug.get_aug_params(aug_name, sev)
                    augmenter = make_augmenter(aug_name, params, 42)
                    corrupted = augmenter([clean], 0)[0]

                noisy = add_image_gaussian_noise(
                    corrupted,
                    SIGMA,
                    stable_seed(0, "extraσ", INDEX, aug_name, sev, int(SIGMA)),
                )

                # vectors at last and at creatures (per layer)
                hs_last_c, _ = hs_at_pos(model, processor, corrupted, prompt, layers_needed, "last")
                hs_last_n, _ = hs_at_pos(model, processor, noisy, prompt, layers_needed, "last")
                hs_cr_c, _ = hs_at_pos(
                    model, processor, corrupted, prompt, layers_needed, creatures_pos
                )
                hs_cr_n, _ = hs_at_pos(
                    model, processor, noisy, prompt, layers_needed, creatures_pos
                )
                vec_last = {
                    L: (hs_last_c[L] - hs_last_n[L]).contiguous() for L in layers_needed
                }
                vec_cr = {L: (hs_cr_c[L] - hs_cr_n[L]).contiguous() for L in layers_needed}
                del hs_last_c, hs_last_n, hs_cr_c, hs_cr_n

                for cfg in STEERS:
                    if cfg["pos"] == "creatures":
                        vec = vec_cr[int(cfg["layer"])]
                        pos = creatures_pos
                    elif cfg["pos"] == "last":
                        vec = vec_last[int(cfg["layer"])]
                        pos = "last"
                    else:
                        vec, pos = None, None
                    text = free_decode_steered(
                        model, processor, corrupted, prompt, layer_modules, cfg, vec, pos
                    )
                    pred = extract_answer_letter(text)
                    pred_text = texts.get(pred, "") if pred else ""
                    rec = {
                        "variant": variant,
                        "aug": aug_name,
                        "severity": sev,
                        "config": cfg["name"],
                        "layer": cfg["layer"],
                        "pos": cfg["pos"],
                        "creatures_pos": creatures_pos,
                        "answer": answer,
                        "pred": pred,
                        "pred_text": pred_text,
                        "correct": bool(pred) and pred == answer,
                        "concept_correct": bool(pred_text) and pred_text == GT_TEXT,
                        "response": text,
                    }
                    rows.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                del vec_last, vec_cr
                torch.cuda.empty_cache()

    summary = {"n_probe": len(PROBE), "steers": STEERS, "by_variant": {}}
    for variant in ("original", "swap"):
        summary["by_variant"][variant] = {}
        for cfg in STEERS:
            name = cfg["name"]
            rs = [r for r in rows if r["variant"] == variant and r["config"] == name]
            n = len(rs)
            letter = sum(r["correct"] for r in rs) / n
            concept = sum(r["concept_correct"] for r in rs) / n
            letters = Counter(r["pred"] or "∅" for r in rs)
            concepts = Counter(r["pred_text"] or "∅" for r in rs)
            clean_rs = [r for r in rs if r["aug"] == "none"][0]
            summary["by_variant"][variant][name] = {
                "n": n,
                "letter_acc": round(letter, 4),
                "concept_acc": round(concept, 4),
                "pred_letter": dict(letters),
                "pred_concept": dict(concepts),
                "clean": {
                    "pred": clean_rs["pred"],
                    "pred_text": clean_rs["pred_text"],
                    "response": clean_rs["response"],
                },
            }
            print(
                f"{variant:8s} {name:32s} letter={letter:.1%} concept={concept:.1%} "
                f"{dict(letters)} clean={clean_rs['pred']}/{clean_rs['pred_text'][:24]}",
                flush=True,
            )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
