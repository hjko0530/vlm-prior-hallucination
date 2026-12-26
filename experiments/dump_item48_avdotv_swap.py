#!/usr/bin/env python3
"""aV·v on original vs A↔D swapped prompt for item 48.

For each prompt variant, v is recomputed as h(prompt,clean)-h(prompt,clean+σ)
at the last token (same as the shuffle eval). Also reports swap aV dotted
with the *original-prompt* v (frozen).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dump_item48_attn_value_dot_v import (  # noqa: E402
    INDEX,
    MAX_SIDE,
    PROMPT,
    SEED,
    SIGMA,
    last_hs,
    resize_max,
    tok_label,
)
from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, build_chat_inputs, stable_seed  # noqa: E402
from run_vlm_robustbench_reason50_top3_allsev_allaugs import add_image_gaussian_noise  # noqa: E402
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT_SWAP = """In nature, what's the relationship between these two creatures?
A. Predatory relationships
B. Parasitic relationships
C. Symbiotic relationship
D. Competitive relationships
Please select the correct answer from the options above. Respond with only the letter of the correct option. Do not explain. Answer:"""

OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_mmbench_item48_text2img_attn")
)


def find_keys(labels: list[str]) -> dict[str, int]:
    out = {}
    for letter in list("ABCD"):
        for i, lab in enumerate(labels):
            if lab == letter and i + 1 < len(labels) and labels[i + 1] in (".", "·."):
                out[letter] = i
                break
    for i, lab in enumerate(labels):
        if "Competitive" in lab:
            out["Competitive"] = i
        if lab in ("·Pred", "Pred"):
            out["Pred"] = i
        if lab.endswith("creatures") or lab == "·creatures":
            out["creatures"] = i
    out["last"] = len(labels) - 1
    return out


def score_prompt(model, processor, layers, n_q, n_kv, head_dim, repeat, img, noisy, prompt):
    inputs = build_chat_inputs(model, processor, prompt, img, answer=None)
    ids = inputs["input_ids"][0]
    image_token_id = int(model.config.image_token_id)
    img_idx = (ids == image_token_id).nonzero(as_tuple=True)[0]
    vis_end = int(model.config.vision_end_token_id)
    after = (ids == vis_end).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    labels = [tok_label(processor.tokenizer, int(t)) for t in ids[text_idx]]

    attns, vals = [], []

    def a_hook(mod, inp, out):
        attns.append(out[1].detach())

    def v_hook(mod, inp, out):
        vals.append(out.detach())

    handles = []
    for layer in layers:
        handles.append(layer.self_attn.register_forward_hook(a_hook))
        handles.append(layer.self_attn.v_proj.register_forward_hook(v_hook))
    with torch.no_grad():
        out_c = model(**inputs, use_cache=False, output_hidden_states=True, output_attentions=True)
    for h in handles:
        h.remove()
    hs_c = last_hs(out_c)
    del out_c
    torch.cuda.empty_cache()

    inputs_n = build_chat_inputs(model, processor, prompt, noisy, answer=None)
    with torch.no_grad():
        out_n = model(**inputs_n, use_cache=False, output_hidden_states=True)
    hs_n = last_hs(out_n)
    del out_n, inputs_n
    torch.cuda.empty_cache()

    nL = len(layers)
    nT = len(labels)
    score = np.zeros((nL, nT), np.float32)
    attn = np.zeros((nL, nT), np.float32)
    v_cpu = []
    v_norm = []
    for L in range(nL):
        A = attns[L][0].float()
        A_ti = A[:, text_idx][:, :, img_idx]
        attn[L] = A_ti.mean(0).sum(1).cpu().numpy()
        v_lin = vals[L][0].float()
        V = v_lin.view(-1, n_kv, head_dim)[img_idx]
        V = V.repeat_interleave(repeat, dim=1).permute(1, 0, 2).contiguous()
        v = (hs_c[L] - hs_n[L])
        v_cpu.append(v.clone())
        v_norm.append(float(v.norm()))
        W = layers[L].self_attn.o_proj.weight.detach().float()
        v_hd = torch.mv(W.T, v.to(W.device)).view(n_q, head_dim)
        sc = torch.einsum("hti,hid,hd->ti", A_ti, V.to(A_ti.device), v_hd.to(A_ti.device))
        score[L] = sc.detach().sum(1).cpu().numpy()
        del A, A_ti, V, sc
    del attns, vals
    torch.cuda.empty_cache()
    return {
        "labels": labels,
        "keys": find_keys(labels),
        "score": score,
        "attn": attn,
        "v": v_cpu,
        "v_norm": np.array(v_norm),
        "A_cache": None,
    }


def score_with_frozen_v(model, processor, layers, n_q, n_kv, head_dim, repeat, img, prompt, v_list):
    """Swap (or any) prompt aV, dotted with a provided per-layer v (CPU tensors)."""
    inputs = build_chat_inputs(model, processor, prompt, img, answer=None)
    ids = inputs["input_ids"][0]
    img_idx = (ids == int(model.config.image_token_id)).nonzero(as_tuple=True)[0]
    vis_end = int(model.config.vision_end_token_id)
    after = (ids == vis_end).nonzero(as_tuple=True)[0]
    text_start = int(after[-1].item()) + 1
    text_idx = torch.arange(text_start, ids.numel(), device=ids.device)
    labels = [tok_label(processor.tokenizer, int(t)) for t in ids[text_idx]]
    attns, vals = [], []

    def a_hook(mod, inp, out):
        attns.append(out[1].detach())

    def v_hook(mod, inp, out):
        vals.append(out.detach())

    handles = []
    for layer in layers:
        handles.append(layer.self_attn.register_forward_hook(a_hook))
        handles.append(layer.self_attn.v_proj.register_forward_hook(v_hook))
    with torch.no_grad():
        model(**inputs, use_cache=False, output_attentions=True)
    for h in handles:
        h.remove()

    nL, nT = len(layers), len(labels)
    score = np.zeros((nL, nT), np.float32)
    for L in range(nL):
        A = attns[L][0].float()
        A_ti = A[:, text_idx][:, :, img_idx]
        v_lin = vals[L][0].float()
        V = v_lin.view(-1, n_kv, head_dim)[img_idx]
        V = V.repeat_interleave(repeat, dim=1).permute(1, 0, 2).contiguous()
        W = layers[L].self_attn.o_proj.weight.detach().float()
        v_hd = torch.mv(W.T, v_list[L].to(W.device)).view(n_q, head_dim)
        sc = torch.einsum("hti,hid,hd->ti", A_ti, V.to(A_ti.device), v_hd.to(A_ti.device))
        score[L] = sc.detach().sum(1).cpu().numpy()
        del A, A_ti, V, sc
    del attns, vals
    torch.cuda.empty_cache()
    return labels, find_keys(labels), score


def main():
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets"))
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    row = next(r for r in ds if int(r["index"]) == INDEX)
    img = resize_max(row["image"].convert("RGB"), MAX_SIDE)
    noisy = add_image_gaussian_noise(
        img, SIGMA, stable_seed(SEED, "extraσ", INDEX, "none", 0, int(SIGMA))
    )

    print("Loading model...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(DEFAULT_MODEL),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(DEFAULT_MODEL), trust_remote_code=False)
    model.eval()
    layers = model.model.language_model.layers
    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_q = int(tcfg.num_attention_heads)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(tcfg.hidden_size) // n_q
    repeat = n_q // n_kv

    print("original prompt...", flush=True)
    orig = score_prompt(model, processor, layers, n_q, n_kv, head_dim, repeat, img, noisy, PROMPT)
    print("swap prompt (new v)...", flush=True)
    swap = score_prompt(model, processor, layers, n_q, n_kv, head_dim, repeat, img, noisy, PROMPT_SWAP)
    print("swap aV · original v (frozen)...", flush=True)
    flabels, fkeys, fscore = score_with_frozen_v(
        model, processor, layers, n_q, n_kv, head_dim, repeat, img, PROMPT_SWAP, orig["v"]
    )

    names = ["A", "D", "Competitive", "Pred", "creatures", "last"]

    def pack(score, vn, keys, names_):
        out = {}
        for n in names_:
            i = keys[n]
            out[n] = {
                "idx": int(i),
                "raw": [round(float(x), 3) for x in score[:, i]],
                "over_v": [round(float(x), 4) for x in score[:, i] / vn],
            }
        return out

    summary = {
        "original": {"keys": orig["keys"], "v_norm": [round(float(x), 3) for x in orig["v_norm"]], "tokens": pack(orig["score"], orig["v_norm"], orig["keys"], names)},
        "swap_new_v": {"keys": swap["keys"], "v_norm": [round(float(x), 3) for x in swap["v_norm"]], "tokens": pack(swap["score"], swap["v_norm"], swap["keys"], names)},
        "swap_frozen_orig_v": {
            "keys": fkeys,
            "v_norm": [round(float(x), 3) for x in orig["v_norm"]],
            "tokens": pack(fscore, orig["v_norm"], fkeys, names),
        },
    }
    (OUT / "avdotv_swap_compare.json").write_text(json.dumps(summary, indent=2))

    # print L18 / L26 / L27
    for L in (18, 26, 27):
        print(f"\n=== 0-index L{L}  (recipe L27 == L26)  score/|v| ===")
        hdr = f"{'token':16s} {'orig':>8s} {'swap_newv':>10s} {'swap_froz':>10s}"
        print(hdr)
        for n in names:
            o = summary["original"]["tokens"][n]["over_v"][L]
            s = summary["swap_new_v"]["tokens"][n]["over_v"][L]
            f = summary["swap_frozen_orig_v"]["tokens"][n]["over_v"][L]
            print(f"{n:16s} {o:+8.3f} {s:+10.3f} {f:+10.3f}")

    layers_x = list(range(28))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=False)
    for ax, n in zip(axes.ravel(), names):
        ax.plot(layers_x, summary["original"]["tokens"][n]["over_v"], label="orig v", lw=1.8)
        ax.plot(layers_x, summary["swap_new_v"]["tokens"][n]["over_v"], label="swap new v", lw=1.8)
        ax.plot(
            layers_x,
            summary["swap_frozen_orig_v"]["tokens"][n]["over_v"],
            label="swap · orig v",
            lw=1.4,
            ls="--",
        )
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axvline(26, color="0.75", lw=0.8, ls=":")
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("layer (0-index)")
        ax.set_ylabel("aV·v / |v|")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Item 48: aV·v / |v| original vs A↔D swap (L26 = steered layer)")
    fig.tight_layout()
    fig.savefig(OUT / "avdotv_swap_compare.png", dpi=150)
    plt.close(fig)
    print("WROTE", OUT / "avdotv_swap_compare.json", flush=True)


if __name__ == "__main__":
    main()
