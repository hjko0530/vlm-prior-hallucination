#!/usr/bin/env python3
"""CF-only per-head image info at last prompt token (VC-style prompt).

For each (pair, task) on the counterfactual image:

  A_img[L,H]   = sum_{j in image} a_{last,j}^{(L,H)}
  aV_norm[L,H] = || sum_{j in image} a_{last,j}^{(L,H)} V_j^{(L,H)} ||_2
  aV_all_norm  = || sum_{all k} a_{last,k} V_k ||_2
  write_frac   = aV_norm / (aV_all_norm + eps)   # fraction of written mass from image

Ranking score (task-specific):
  info = A_img * aV_norm

Memory-safe: reduce inside attention hooks; never store full [H,Q,K] maps.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_cdh_bench_attn_cs_cf_gauss import token_indices  # noqa: E402
from run_cdh_bench_noisy_minus_gauss_steer import CDH_ROOT, image_path, resize_max  # noqa: E402
from run_cdh_bench_prompt_vc_style_noco_t import build_prompt  # noqa: E402
from run_visual_counterfact_lowrank_steer import DEFAULT_MODEL, build_chat_inputs  # noqa: E402

OUT_DEFAULT = HERE.parent / "outputs" / "qwen25_cdh_cf_img_info_vc_style_n50"
MAX_SIDE = 768


@torch.no_grad()
def extract_cf_img_info(model, processor, image: Image.Image, prompt: str) -> dict:
    inputs = build_chat_inputs(model, processor, prompt, image, answer=None)
    img_idx, _text_idx, last_pos = token_indices(model, inputs)
    img_idx = img_idx.to(inputs["input_ids"].device)

    tcfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    n_q = int(tcfg.num_attention_heads)
    n_kv = int(tcfg.num_key_value_heads)
    head_dim = int(tcfg.hidden_size) // n_q
    repeat = n_q // n_kv
    layers = model.model.language_model.layers
    nL = len(layers)

    # Capture V per layer (seq, n_kv*d) — modest size
    vals: list[torch.Tensor | None] = [None] * nL

    def make_v_hook(Li: int):
        def v_hook(_mod, _inp, out):
            vals[Li] = out[0].detach()  # [seq, n_kv*d]

        return v_hook

    # Reduce attention immediately in hook
    A_img = np.zeros((nL, n_q), np.float32)
    aV_norm = np.zeros((nL, n_q), np.float32)
    aV_all_norm = np.zeros((nL, n_q), np.float32)
    write_frac = np.zeros((nL, n_q), np.float32)

    layer_i = {"i": 0}

    def attn_hook(_mod, _inp, output):
        Li = layer_i["i"]
        layer_i["i"] += 1
        w = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if w is None or vals[Li] is None:
            return
        A = w[0].float()  # [H, Q, K]
        A_last = A[:, last_pos, :]  # [H, K]
        mass = A_last[:, img_idx].sum(dim=-1)  # [H]
        A_img[Li] = mass.detach().cpu().numpy()

        v_lin = vals[Li].float()  # [seq, n_kv*d]
        V = v_lin.view(-1, n_kv, head_dim)  # [seq, n_kv, d]
        V = V.repeat_interleave(repeat, dim=1)  # [seq, H, d]
        V = V.permute(1, 0, 2).contiguous()  # [H, seq, d]

        # image write
        aV_img = torch.einsum("hi,hid->hd", A_last[:, img_idx], V[:, img_idx, :])
        # all-key write
        aV_all = torch.einsum("hk,hkd->hd", A_last, V)
        n_img = aV_img.norm(dim=-1)
        n_all = aV_all.norm(dim=-1).clamp_min(1e-8)
        aV_norm[Li] = n_img.detach().cpu().numpy()
        aV_all_norm[Li] = n_all.detach().cpu().numpy()
        write_frac[Li] = (n_img / n_all).detach().cpu().numpy()

        # free large tensors ASAP
        del A, A_last, V, aV_img, aV_all, v_lin
        vals[Li] = None

    handles = []
    for Li, layer in enumerate(layers):
        handles.append(layer.self_attn.v_proj.register_forward_hook(make_v_hook(Li)))
        handles.append(layer.self_attn.register_forward_hook(attn_hook))

    model(**inputs, use_cache=False, output_attentions=True)
    for h in handles:
        h.remove()
    torch.cuda.empty_cache()

    info = A_img * aV_norm
    return {
        "n_img": int(img_idx.numel()),
        "A_img": A_img,
        "aV_norm": aV_norm,
        "aV_all_norm": aV_all_norm,
        "write_frac": write_frac,
        "info": info,  # A_img * aV_norm
    }


def top_heads(mat: np.ndarray, k: int = 20) -> list[dict]:
    nH = mat.shape[1]
    flat = mat.reshape(-1)
    out = []
    for fi in np.argsort(flat)[::-1][:k]:
        L, h = divmod(int(fi), nH)
        out.append({"head": f"L{L}H{h}", "layer": L, "head_idx": h, "score": float(flat[fi])})
    return out


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cdh_root", type=Path, default=CDH_ROOT)
    p.add_argument("--out_dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--tasks", nargs="+", default=["qa"])
    p.add_argument("--max_side", type=int, default=MAX_SIDE)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))

    items = [
        json.loads(l)
        for l in (args.cdh_root / "data" / "benchmark.jsonl").read_text().splitlines()
        if l.strip()
    ][: args.limit]
    images_root = args.cdh_root / "data" / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "cf_img_info.jsonl"

    print(
        f"CF image-info extract VC-style n={len(items)} tasks={args.tasks}",
        flush=True,
    )
    print("A_img + ||aV_img|| at last token; rank by info=A_img*aV_norm", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()

    meta = []
    info_stack = []
    t0 = time.time()
    with jsonl.open("w") as fout:
        for item in items:
            pid = item["pair_id"]
            cf_img = resize_max(
                Image.open(
                    image_path(images_root, item["subcategory"], pid, "counterfactual")
                ).convert("RGB"),
                args.max_side,
            )
            for task in args.tasks:
                prompt = build_prompt(item, task)
                m = extract_cf_img_info(model, processor, cf_img, prompt)
                rec = {
                    "pair_id": pid,
                    "pair_name": item.get("pair_name"),
                    "category": item.get("category"),
                    "task": task,
                    "setting": "counterfactual",
                    "n_img": m["n_img"],
                    "top20_info": top_heads(m["info"], 20),
                    "top20_A_img": top_heads(m["A_img"], 20),
                    "top20_aV_norm": top_heads(m["aV_norm"], 20),
                    "A_img_mean": float(m["A_img"].mean()),
                    "aV_norm_mean": float(m["aV_norm"].mean()),
                }
                # store full maps as lists only in npz; jsonl keeps tops + means
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                meta.append({"pair_id": pid, "task": task})
                info_stack.append(
                    {
                        "A_img": m["A_img"].astype(np.float16),
                        "aV_norm": m["aV_norm"].astype(np.float16),
                        "aV_all_norm": m["aV_all_norm"].astype(np.float16),
                        "write_frac": m["write_frac"].astype(np.float16),
                        "info": m["info"].astype(np.float16),
                    }
                )
                tops = ", ".join(
                    f"{x['head']}={x['score']:.3f}" for x in rec["top20_info"][:5]
                )
                print(
                    f"  {pid} {task} n_img={m['n_img']} "
                    f"meanA={rec['A_img_mean']:.4f} mean||aV||={rec['aV_norm_mean']:.3f} "
                    f"top: {tops} t={time.time()-t0:.0f}s",
                    flush=True,
                )

    np.savez_compressed(
        args.out_dir / "cf_img_info_heads.npz",
        A_img=np.stack([x["A_img"] for x in info_stack]),
        aV_norm=np.stack([x["aV_norm"] for x in info_stack]),
        aV_all_norm=np.stack([x["aV_all_norm"] for x in info_stack]),
        write_frac=np.stack([x["write_frac"] for x in info_stack]),
        info=np.stack([x["info"] for x in info_stack]),
        meta=json.dumps(meta),
        note="CF only; last-token A_img and ||sum_j a_j V_j|| over image keys; info=A_img*aV_norm",
    )
    print("DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
