#!/usr/bin/env python3
"""R-Bench baseline on Qwen2.5-VL-3B: MCQ + VQA + CAP, ref and dis images.

Absolute robustness: score on dis_image.
Relative robustness: whether ref and dis predictions agree (and match GT for MCQ).

Scoring (offline, no GPT judge):
  MCQ: extract letter vs GT
  VQA: soft contain / normalized equality (0/1)
  CAP: max soft overlap vs reference caption list (0/1 if >=0.3 token F1 or contain)

Raw responses saved for optional GPT re-judge later.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))
from evaluate import extract_answer_letter  # noqa: E402

DEFAULT_DATA = HERE.parent / "benchmarks" / "R-Bench" / "All.parquet"
DEFAULT_MODEL = HERE.parent / "Qwen2.5-VL-3B-Instruct"
DEFAULT_OUT = Path(
    str(HERE.parent / "outputs" / "qwen25_3b_rbench_full")
)

# Official R-Bench distortion index → name (from paper / Ref_Release ordering)
DISTORTION_NAMES = {
    1: "motion_blur",
    2: "defocus_blur",
    3: "lens_blur",
    4: "gaussian_blur",
    5: "brightness",
    6: "contrast",
    7: "saturate",
    8: "overexposure",
    9: "underexposure",
    10: "color_cast",
    11: "gaussian_noise",
    12: "shot_noise",
    13: "impulse_noise",
    14: "iso_noise",
    15: "jpeg",
    16: "webp",
    17: "pixelate",
    18: "quantize",
    19: "resize",
    20: "spatter",
    21: "frost",
    22: "fog",
    23: "snow",
    24: "rain",
    25: "haze",
    26: "low_light",
    27: "moire",
    28: "elastic",
    29: "zoom_blur",
    30: "glass_blur",
    31: "resolution",
    32: "watermark",
    33: "other_wild",
}


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def bytes_to_pil(obj) -> Image.Image:
    if isinstance(obj, dict):
        b = obj.get("bytes")
    else:
        b = obj
    return Image.open(io.BytesIO(b)).convert("RGB")


def build_prompt(task: str, question: str, choice: str) -> str:
    if task == "MCQ":
        return (
            f"{question}\n{choice}\n"
            "Answer with the option's letter from the given choices directly."
        )
    if task == "VQA":
        return f"{question}. Please answer no more than 10 words"
    if task == "CAP":
        return (
            "Please describe this image in general. Directly provide the description, "
            "do not include prefix like 'This image depicts'"
        )
    raise ValueError(task)


def norm_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def token_f1(pred: str, ref: str) -> float:
    p = set(norm_text(pred).split())
    r = set(norm_text(ref).split())
    if not p or not r:
        return 0.0
    inter = len(p & r)
    if inter == 0:
        return 0.0
    prec = inter / len(p)
    rec = inter / len(r)
    return 2 * prec * rec / (prec + rec)


def parse_cap_refs(answer: str):
    try:
        refs = ast.literal_eval(answer)
        if isinstance(refs, list):
            return [str(x) for x in refs]
    except Exception:
        pass
    return [str(answer)]


def score_response(task: str, response: str, answer: str, choice: str):
    """Return (correct_bool, pred_parsed, score_float)."""
    if task == "MCQ":
        pred = extract_answer_letter(response) or ""
        gt = str(answer).strip().upper()[:1]
        ok = bool(pred) and pred.upper()[:1] == gt
        return ok, pred, float(ok)

    if task == "VQA":
        pred = response.strip()
        gt = str(answer).strip()
        pn, gn = norm_text(pred), norm_text(gt)
        ok = (gn and (gn == pn or gn in pn or pn in gn)) or token_f1(pred, gt) >= 0.5
        return bool(ok), pred, float(ok)

    # CAP
    refs = parse_cap_refs(answer)
    pred = response.strip()
    best = max((token_f1(pred, r) for r in refs), default=0.0)
    contain = any(norm_text(r) in norm_text(pred) or norm_text(pred) in norm_text(r) for r in refs if norm_text(r))
    ok = best >= 0.3 or contain
    return bool(ok), pred[:300], float(best if best else ok)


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


def load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["i"], r["image_kind"]))
    return done


def summarize(jsonl: Path, out_dir: Path):
    rows = [json.loads(l) for l in jsonl.open() if l.strip()]
    by = defaultdict(dict)  # i -> {ref:.., dis:..}
    for r in rows:
        by[r["i"]][r["image_kind"]] = r

    abs_scores = defaultdict(list)  # (type, strength) on dis
    rel_agree = defaultdict(list)
    fam = defaultdict(list)
    overall_abs = []
    overall_rel = []

    for i, pair in by.items():
        if "dis" not in pair or "ref" not in pair:
            continue
        d, rf = pair["dis"], pair["ref"]
        task = d["type"]
        strength = d["strength"]
        dist = d["distortion"]
        abs_ok = bool(d["correct"])
        agree = norm_text(d["pred"]) == norm_text(rf["pred"]) if task != "MCQ" else (
            (d.get("pred_letter") or extract_answer_letter(d["response"]) or "")
            == (rf.get("pred_letter") or extract_answer_letter(rf["response"]) or "")
            and bool(d["pred_letter"] or d["pred"])
        )
        if task == "MCQ":
            agree = (str(d.get("pred_letter") or "").upper()[:1] == str(rf.get("pred_letter") or "").upper()[:1]
                     and bool(d.get("pred_letter")))
        abs_scores[(task, strength)].append(abs_ok)
        rel_agree[(task, strength)].append(bool(agree))
        fam[(DISTORTION_NAMES.get(dist, str(dist)), strength)].append(abs_ok)
        overall_abs.append(abs_ok)
        overall_rel.append(bool(agree))

    summary = {
        "n_pairs": len(by),
        "n_rows": len(rows),
        "absolute_overall": sum(overall_abs) / len(overall_abs) if overall_abs else None,
        "relative_overall": sum(overall_rel) / len(overall_rel) if overall_rel else None,
        "absolute_by_type_strength": {
            f"{t}_s{s}": sum(v) / len(v) for (t, s), v in sorted(abs_scores.items())
        },
        "relative_by_type_strength": {
            f"{t}_s{s}": sum(v) / len(v) for (t, s), v in sorted(rel_agree.items())
        },
        "absolute_by_task": {},
        "worst_distortions": [],
    }
    for task in ["MCQ", "VQA", "CAP"]:
        xs = [ok for (t, _), v in abs_scores.items() if t == task for ok in v]
        summary["absolute_by_task"][task] = sum(xs) / len(xs) if xs else None

    # aggregate distortion mean abs
    dist_acc = defaultdict(list)
    for (name, sev), v in fam.items():
        dist_acc[name].extend(v)
    worst = sorted(
        [{"distortion": k, "acc": sum(v) / len(v), "n": len(v)} for k, v in dist_acc.items()],
        key=lambda x: x["acc"],
    )
    summary["worst_distortions"] = worst[:15]
    summary["best_distortions"] = worst[-5:][::-1]
    dump(out_dir / "summary.json", summary)
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max_new_tokens_mcq", type=int, default=16)
    p.add_argument("--max_new_tokens_vqa", type=int, default=32)
    p.add_argument("--max_new_tokens_cap", type=int, default=96)
    p.add_argument("--limit", type=int, default=0, help="If >0, only first N samples")
    p.add_argument("--analyze_only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        import torch.cuda.memory as _m

        _m.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pair_results.jsonl"

    if args.analyze_only:
        s = summarize(jsonl, out_dir)
        print(json.dumps({k: s[k] for k in ["absolute_overall", "relative_overall", "absolute_by_task"]}, indent=2))
        return

    print(f"Loading table {args.data}", flush=True)
    table = pq.read_table(str(args.data))
    n = table.num_rows
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    print(f"n={n} model={args.model_path}", flush=True)

    dump(
        out_dir / "run_config.json",
        {
            "data": str(args.data),
            "model": str(args.model_path),
            "n": n,
            "tasks": ["MCQ", "VQA", "CAP"],
            "images": ["ref", "dis"],
            "scoring": "offline heuristic (MCQ letter; VQA/CAP soft match)",
            "note": "Official R-Bench VQA/CAP use GPT judge; raw responses kept for rejudge",
        },
    )

    done = load_done(jsonl)
    print(f"resume done={len(done)} / {n * 2}", flush=True)

    print("Loading model...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=False)
    model.eval()

    tok = {
        "MCQ": args.max_new_tokens_mcq,
        "VQA": args.max_new_tokens_vqa,
        "CAP": args.max_new_tokens_cap,
    }

    t0 = time.time()
    ran = 0
    with jsonl.open("a") as fout:
        for i in range(n):
            row = {c: table.column(c)[i].as_py() for c in table.column_names}
            task = row["type"]
            prompt = build_prompt(task, row["question"], row["choice"])
            for kind, key in [("ref", "ref_image"), ("dis", "dis_image")]:
                if (i, kind) in done:
                    continue
                try:
                    img = bytes_to_pil(row[key])
                    text = free_decode(model, processor, img, prompt, tok[task])
                except Exception as e:
                    print(f"ERR i={i} {kind}: {e}", flush=True)
                    text = ""
                ok, pred, score = score_response(task, text, row["answer"], row["choice"])
                pred_letter = extract_answer_letter(text) if task == "MCQ" else None
                rec = {
                    "i": i,
                    "name": row["name"],
                    "type": task,
                    "distortion": int(row["distortion"]),
                    "distortion_name": DISTORTION_NAMES.get(int(row["distortion"]), str(row["distortion"])),
                    "strength": int(row["strength"]),
                    "image_kind": kind,
                    "question": row["question"],
                    "choice": row["choice"],
                    "answer": row["answer"],
                    "response": text,
                    "pred": pred,
                    "pred_letter": pred_letter,
                    "correct": ok,
                    "score": score,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((i, kind))
                ran += 1
            if (i + 1) % 20 == 0 or i == 0:
                rate = ran / max(time.time() - t0, 1e-6)
                left = n * 2 - len(done)
                eta = left / rate / 3600 if rate > 0 else float("inf")
                print(
                    f"  i={i+1}/{n} ran={ran} done={len(done)}/{n*2} "
                    f"{rate:.2f} eval/s ETA={eta:.2f}h",
                    flush=True,
                )
            if (i + 1) % 100 == 0:
                try:
                    summarize(jsonl, out_dir)
                except Exception as e:
                    print("summarize warn", e, flush=True)

    summary = summarize(jsonl, out_dir)
    print("DONE", out_dir, flush=True)
    print(
        "abs",
        summary.get("absolute_overall"),
        "rel",
        summary.get("relative_overall"),
        "by_task",
        summary.get("absolute_by_task"),
        flush=True,
    )


if __name__ == "__main__":
    main()
