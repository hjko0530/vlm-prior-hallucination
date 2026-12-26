#!/usr/bin/env python3
"""R-Bench MCQ-only baseline on LLaVA-1.5-7B: ref vs dis images.

Smallest common LLaVA-1.5 checkpoint (7B HF). Letter match scoring.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "vlm_robustbench" / "code"))

from evaluate import extract_answer_letter  # noqa: E402
from run_llava15_steer_common import build_llava_inputs, load_llava  # noqa: E402

DEFAULT_DATA = HERE.parent / "benchmarks" / "R-Bench" / "All.parquet"
DEFAULT_MODEL = Path(str(HERE.parent / "models" / "llava-1.5-7b-hf"))
DEFAULT_OUT = Path(
    str(HERE.parent / "outputs" / "llava15_7b_rbench_mcq_full")
)


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def bytes_to_pil(obj) -> Image.Image:
    b = obj["bytes"] if isinstance(obj, dict) else obj
    return Image.open(io.BytesIO(b)).convert("RGB")


def mcq_prompt(question: str, choice: str) -> str:
    return (
        f"{question}\n{choice}\n"
        "Answer with the option's letter from the given choices directly."
    )


@torch.no_grad()
def free_decode(model, processor, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
    inputs = build_llava_inputs(model, processor, prompt, image, answer=None)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[-1] :]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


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
    by = defaultdict(dict)
    for r in rows:
        by[r["i"]][r["image_kind"]] = r

    overall_ref, overall_dis = [], []
    by_str = defaultdict(lambda: {"ref": [], "dis": []})
    flips = {"w2c": 0, "c2w": 0, "both_t": 0, "both_f": 0}

    for i, pair in by.items():
        if "ref" not in pair or "dis" not in pair:
            continue
        rb = bool(pair["ref"]["correct"])
        db = bool(pair["dis"]["correct"])
        overall_ref.append(rb)
        overall_dis.append(db)
        s = int(pair["dis"]["strength"])
        by_str[s]["ref"].append(rb)
        by_str[s]["dis"].append(db)
        if rb and db:
            flips["both_t"] += 1
        elif (not rb) and (not db):
            flips["both_f"] += 1
        elif (not rb) and db:
            flips["w2c"] += 1
        else:
            flips["c2w"] += 1

    def acc(xs):
        return sum(xs) / len(xs) if xs else None

    summary = {
        "model": "llava-1.5-7b-hf",
        "task": "MCQ",
        "n_pairs": len(overall_ref),
        "n_rows": len(rows),
        "ref_acc": acc(overall_ref),
        "dis_acc": acc(overall_dis),
        "delta_ref_minus_dis": (acc(overall_ref) - acc(overall_dis))
        if overall_ref
        else None,
        "flips": flips,
        "by_strength": {
            f"s{s}": {
                "n": len(v["ref"]),
                "ref": acc(v["ref"]),
                "dis": acc(v["dis"]),
                "delta_ref_minus_dis": acc(v["ref"]) - acc(v["dis"]),
            }
            for s, v in sorted(by_str.items())
        },
    }
    dump(out_dir / "summary.json", summary)
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--analyze_only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pair_results.jsonl"

    if args.analyze_only:
        s = summarize(jsonl, out_dir)
        print(json.dumps(s, indent=2))
        return

    print(f"Loading {args.data}", flush=True)
    table = pq.read_table(str(args.data))
    types = [table.column("type")[i].as_py() for i in range(table.num_rows)]
    idxs = [i for i, t in enumerate(types) if t == "MCQ"]
    print(f"MCQ n={len(idxs)} model={args.model_path}", flush=True)
    dump(
        out_dir / "run_config.json",
        {
            "model": str(args.model_path),
            "data": str(args.data),
            "task": "MCQ",
            "n": len(idxs),
            "protocol": "free decode on ref_image and dis_image; letter match",
        },
    )

    done = load_done(jsonl)
    print(f"resume done={len(done)} / {len(idxs) * 2}", flush=True)

    print("Loading LLaVA-1.5-7B...", flush=True)
    model, processor = load_llava(args.model_path, device=0)

    t0 = time.time()
    ran = 0
    with jsonl.open("a") as fout:
        for j, i in enumerate(idxs):
            row = {c: table.column(c)[i].as_py() for c in table.column_names}
            prompt = mcq_prompt(row["question"], row["choice"])
            gt = str(row["answer"]).strip().upper()[:1]
            for kind, img_key in (("ref", "ref_image"), ("dis", "dis_image")):
                if (i, kind) in done:
                    continue
                img = bytes_to_pil(row[img_key])
                try:
                    text = free_decode(model, processor, img, prompt, args.max_new_tokens)
                except Exception as e:
                    print(f"ERR i={i} {kind}: {e}", flush=True)
                    text = ""
                pred = extract_answer_letter(text) or ""
                ok = bool(pred) and pred.upper()[:1] == gt
                rec = {
                    "i": i,
                    "name": row["name"],
                    "type": "MCQ",
                    "image_kind": kind,
                    "distortion": int(row["distortion"]),
                    "strength": int(row["strength"]),
                    "answer": gt,
                    "response": text,
                    "pred_letter": pred.upper()[:1] if pred else "",
                    "correct": ok,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((i, kind))
                ran += 1

            if (j + 1) % 20 == 0 or j == 0:
                rate = ran / max(time.time() - t0, 1e-6)
                left = len(idxs) * 2 - len(done)
                eta = left / rate / 3600 if rate > 0 else float("inf")
                print(
                    f"  j={j+1}/{len(idxs)} ran={ran} done={len(done)}/{len(idxs)*2} "
                    f"{rate:.2f} eval/s ETA={eta:.2f}h",
                    flush=True,
                )
            if (j + 1) % 50 == 0:
                try:
                    summarize(jsonl, out_dir)
                except Exception as e:
                    print("summarize warn", e, flush=True)

    summary = summarize(jsonl, out_dir)
    print("DONE", out_dir, flush=True)
    print(
        f"ref={summary['ref_acc']:.4f} dis={summary['dis_acc']:.4f} "
        f"ref-dis={summary['delta_ref_minus_dis']:+.4f} flips={summary['flips']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
