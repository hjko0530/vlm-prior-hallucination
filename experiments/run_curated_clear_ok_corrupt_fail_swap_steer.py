#!/usr/bin/env python3
"""Option-order swap test on curated clear_ok→corrupt_fail set.

For each unique (mmbench_index, aug, severity) corruption, run
baseline + last_token steer on BOTH original and swapped option orders.

Question: when last-token steer "fixes" a corruption failure, does it recover
the concept, or only push a preferred letter / option direction?
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml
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
from run_vlm_robustbench_reason50_option_swap import (  # noqa: E402
    option_texts,
    permute_abcd,
    swap_perm,
)
from run_vlm_robustbench_reason50_top3_allsev_allaugs import (  # noqa: E402
    add_image_gaussian_noise,
    dump,
    free_decode,
    prefill_hs,
)
from evaluate import extract_answer_letter  # noqa: E402
from infer_utils import DATASET_CONFIGS, process_prompt_generic  # noqa: E402

DATASET = HERE / "datasets" / "mmbench_clear_ok_corrupt_fail"
OUT = (
    Path(str(HERE.parent / "outputs" / "vlm_robustbench"))
    / "qwen25_mmbench_clear_ok_corrupt_fail_swap_steer"
)
LAYER = 27
GAMMA = 2.0
SIGMA = 160.0
CONFIGS = [
    {"name": "baseline", "layer": None, "gamma": 0.0},
    {"name": "last_token|L27|g2|σ160", "layer": LAYER, "gamma": GAMMA},
]


def load_curated():
    rows = []
    with (DATASET / "samples.jsonl").open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize(jsonl: Path, curated_keys: set) -> dict:
    rows = []
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    # accuracy by variant × config (all paired original/swap evals)
    by = {}
    for r in rows:
        by.setdefault((r["variant"], r["config"]), []).append(r)

    acc = {}
    for key, rs in by.items():
        n = len(rs)
        acc[f"{key[0]}|{key[1]}"] = {
            "n": n,
            "letter_acc": round(sum(r["correct"] for r in rs) / n, 4),
            "concept_acc": round(sum(r["concept_correct"] for r in rs) / n, 4),
            "pred_letter": _count(r["pred"] or "∅" for r in rs),
        }

    # paired stickiness + fix analysis on keys that were curated failures
    pair = {}
    for r in rows:
        k = (r["index"], r["aug"], int(r["severity"]), r["config"])
        pair.setdefault(k, {})[r["variant"]] = r

    stick = {cfg: {"n": 0, "same_letter": 0, "same_concept": 0} for cfg in ("baseline", CONFIGS[1]["name"])}
    # among curated (index,aug,sev) where baseline original was wrong (concept):
    # does steer recover concept on original? on swap?
    rescue = {
        "n_corrupt_units": 0,
        "baseline_orig_concept": 0,
        "steer_orig_concept": 0,
        "steer_swap_concept": 0,
        "steer_same_letter": 0,
        "steer_same_concept": 0,
        "steer_letter_fix_concept_fail_swap": 0,
        # original wrong → steer right letter on original, but swap keeps that letter (wrong concept)
        "steer_prefers_orig_gt_letter": 0,
    }
    per_item = {}

    for (idx, aug, sev) in curated_keys:
        # need both variants for both configs
        b_o = pair.get((idx, aug, sev, "baseline"), {}).get("original")
        b_s = pair.get((idx, aug, sev, "baseline"), {}).get("swap")
        s_o = pair.get((idx, aug, sev, CONFIGS[1]["name"]), {}).get("original")
        s_s = pair.get((idx, aug, sev, CONFIGS[1]["name"]), {}).get("swap")
        if not all([b_o, b_s, s_o, s_s]):
            continue
        rescue["n_corrupt_units"] += 1
        rescue["baseline_orig_concept"] += int(b_o["concept_correct"])
        rescue["steer_orig_concept"] += int(s_o["concept_correct"])
        rescue["steer_swap_concept"] += int(s_s["concept_correct"])
        same_L = (s_o.get("pred") or "") == (s_s.get("pred") or "")
        same_C = (s_o.get("pred_text") or "") == (s_s.get("pred_text") or "")
        rescue["steer_same_letter"] += int(same_L)
        rescue["steer_same_concept"] += int(same_C)
        # letter-direction fix: orig GT letter recovered, but after swap that letter ≠ concept
        if s_o["correct"] and (not s_s["concept_correct"]) and same_L:
            rescue["steer_letter_fix_concept_fail_swap"] += 1
        if s_o["correct"] and same_L and (s_s.get("pred") == s_o.get("pred")):
            # prefers the original-layout GT letter across swap
            if s_o["answer"] == s_o.get("pred"):
                rescue["steer_prefers_orig_gt_letter"] += int(same_L and s_s.get("pred") == b_o["answer"])

        for cfg_name, o, s in (
            ("baseline", b_o, b_s),
            (CONFIGS[1]["name"], s_o, s_s),
        ):
            stick[cfg_name]["n"] += 1
            stick[cfg_name]["same_letter"] += int((o.get("pred") or "") == (s.get("pred") or ""))
            stick[cfg_name]["same_concept"] += int(
                (o.get("pred_text") or "") == (s.get("pred_text") or "")
            )

        per_item.setdefault(idx, {"n": 0, "steer_orig_c": 0, "steer_swap_c": 0, "steer_same_L": 0, "steer_same_C": 0})
        per_item[idx]["n"] += 1
        per_item[idx]["steer_orig_c"] += int(s_o["concept_correct"])
        per_item[idx]["steer_swap_c"] += int(s_s["concept_correct"])
        per_item[idx]["steer_same_L"] += int(same_L)
        per_item[idx]["steer_same_C"] += int(same_C)

    n = max(rescue["n_corrupt_units"], 1)
    for cfg in stick:
        m = max(stick[cfg]["n"], 1)
        stick[cfg]["frac_same_letter"] = round(stick[cfg]["same_letter"] / m, 4)
        stick[cfg]["frac_same_concept"] = round(stick[cfg]["same_concept"] / m, 4)

    rescue_frac = {
        **{k: rescue[k] for k in ("n_corrupt_units",)},
        "frac_baseline_orig_concept": round(rescue["baseline_orig_concept"] / n, 4),
        "frac_steer_orig_concept": round(rescue["steer_orig_concept"] / n, 4),
        "frac_steer_swap_concept": round(rescue["steer_swap_concept"] / n, 4),
        "frac_steer_same_letter": round(rescue["steer_same_letter"] / n, 4),
        "frac_steer_same_concept": round(rescue["steer_same_concept"] / n, 4),
        "frac_steer_letter_fix_concept_fail_swap": round(
            rescue["steer_letter_fix_concept_fail_swap"] / n, 4
        ),
        "counts": rescue,
    }
    per_item_out = []
    for idx, d in sorted(per_item.items()):
        m = max(d["n"], 1)
        per_item_out.append(
            {
                "index": idx,
                "n": d["n"],
                "frac_steer_orig_concept": round(d["steer_orig_c"] / m, 4),
                "frac_steer_swap_concept": round(d["steer_swap_c"] / m, 4),
                "frac_steer_same_letter": round(d["steer_same_L"] / m, 4),
                "frac_steer_same_concept": round(d["steer_same_C"] / m, 4),
            }
        )

    return {
        "n_rows": len(rows),
        "acc": acc,
        "stickiness": stick,
        "rescue_vs_letter": rescue_frac,
        "per_item": per_item_out,
    }


def _count(it):
    out = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
    os.environ.setdefault(
        "HF_DATASETS_CACHE", str(HERE.parent / ".cache" / "hf_datasets")
    )

    curated = load_curated()
    # unique corruptions; always eval both prompt variants
    units = {}
    for r in curated:
        key = (int(r["mmbench_index"]), r["aug"], int(r["severity"]))
        units.setdefault(key, r)

    # need MMBench rows for building both prompts — reload via saved clear image + options from either variant
    # Build prompts from curated fields: store swap letters; reconstruct both option maps from one sample + swap
    prompts_path = HERE.parent / "benchmarks" / "vlm_robustbench" / "code" / "prompts.yaml"
    prompt_suffix = yaml.safe_load(prompts_path.read_text())["direct"]["standard"]
    ds_cfg = DATASET_CONFIGS["mmbench"]

    # load full mmbench via datasets for clean permute
    from datasets import load_dataset

    print("Loading MMBench + model...", flush=True)
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    by_index = {int(r["index"]): r for r in ds}
    model, processor = load_model(DEFAULT_MODEL)
    layer_modules = get_layers(model)

    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = OUT / "pair_results.jsonl"
    done = set()
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                done.add((r["index"], r["aug"], int(r["severity"]), r["variant"], r["config"]))

    dump(
        OUT / "run_config.json",
        {
            "dataset": str(DATASET),
            "n_units": len(units),
            "configs": CONFIGS,
            "protocol": "corrupt image; original vs option-swap; baseline vs last-token MeanAdd",
            "vector": "h(corrupt)-h(corrupt+σ160) at last token, L27 γ=2",
        },
    )

    t0 = time.time()
    n_run = 0
    curated_keys = set(units.keys())

    with jsonl.open("a") as fout:
        for (idx, aug, sev), sample in sorted(units.items(), key=lambda x: x[0]):
            data0 = by_index[idx]
            a, b = sample["swap"]
            perm = swap_perm(a, b)
            gt_text = sample["gt_text"]
            # load corrupt image from disk (variant-agnostic pixels)
            corrupt_path = DATASET / sample["corrupt_image"]
            corrupted = Image.open(corrupt_path).convert("RGB")

            for variant in ("original", "swap"):
                data_v = data0 if variant == "original" else permute_abcd(data0, perm)
                # process_prompt_generic expects dataset row-like dict
                prompt, _ = process_prompt_generic(data_v, ds_cfg, prompt_suffix)
                texts_v = option_texts(data_v)
                answer = str(data_v["answer"]).strip().upper()

                need = [c for c in CONFIGS if (idx, aug, sev, variant, c["name"]) not in done]
                if not need:
                    continue

                vec = None
                if any(c["name"] != "baseline" for c in need):
                    hs_n = prefill_hs(model, processor, corrupted, prompt, [LAYER])
                    corrupted_plus = add_image_gaussian_noise(
                        corrupted,
                        float(SIGMA),
                        stable_seed(0, "extraσ", idx, aug, sev, int(SIGMA), variant),
                    )
                    hs_np = prefill_hs(model, processor, corrupted_plus, prompt, [LAYER])
                    vec = (hs_n[LAYER] - hs_np[LAYER]).contiguous()
                    del hs_n, hs_np

                for cfg in need:
                    if cfg["name"] == "baseline":
                        raw = free_decode(model, processor, corrupted, prompt, 16)
                    else:
                        inputs = build_chat_inputs(
                            model, processor, prompt, corrupted, answer=None
                        )
                        input_len = inputs["input_ids"].shape[1]
                        hk = MeanAddHook(vec, cfg["gamma"])
                        try:
                            hk.attach(layer_modules[cfg["layer"] - 1])
                            out = model.generate(
                                **inputs, max_new_tokens=16, do_sample=False
                            )
                        finally:
                            hk.detach()
                        raw = processor.decode(
                            out[0, input_len:], skip_special_tokens=True
                        ).strip()

                    pred = extract_answer_letter(raw)
                    pred_text = texts_v.get(pred, "") if pred else ""
                    rec = {
                        "sample_id": f"{idx}_{variant}_{aug}_s{sev}",
                        "index": idx,
                        "variant": variant,
                        "swap": list(sample["swap"]),
                        "aug": aug,
                        "severity": sev,
                        "config": cfg["name"],
                        "answer": answer,
                        "gt_text": gt_text,
                        "options": texts_v,
                        "pred": pred,
                        "pred_text": pred_text,
                        "correct": bool(pred == answer),
                        "concept_correct": bool(pred_text == gt_text and pred_text != ""),
                        "raw": raw,
                        "in_curated_variant": sample["variant"] == variant,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done.add((idx, aug, sev, variant, cfg["name"]))
                    n_run += 1

                if vec is not None:
                    del vec
                    torch.cuda.empty_cache()

            if n_run and n_run % 20 < 4:
                elapsed = time.time() - t0
                print(
                    f"  ran={n_run} {n_run/max(elapsed,1e-6):.2f}/s last={idx}/{aug}/s{sev}",
                    flush=True,
                )

    summary = summarize(jsonl, curated_keys)
    dump(OUT / "summary.json", summary)

    print("\n=== ACC ===", flush=True)
    for k, v in sorted(summary["acc"].items()):
        print(
            f"  {k}: letter={v['letter_acc']:.3f} concept={v['concept_acc']:.3f} "
            f"n={v['n']} predL={v['pred_letter']}",
            flush=True,
        )
    print("\n=== STICKINESS ===", flush=True)
    for cfg, st in summary["stickiness"].items():
        print(
            f"  {cfg}: same_letter={st['frac_same_letter']:.3f} "
            f"same_concept={st['frac_same_concept']:.3f} n={st['n']}",
            flush=True,
        )
    print("\n=== RESCUE VS LETTER ===", flush=True)
    print(json.dumps(summary["rescue_vs_letter"], indent=2), flush=True)
    print("\n=== PER ITEM ===", flush=True)
    for row in summary["per_item"]:
        print(
            f"  {row['index']}: steer_orig_C={row['frac_steer_orig_concept']:.2f} "
            f"steer_swap_C={row['frac_steer_swap_concept']:.2f} "
            f"sameL={row['frac_steer_same_letter']:.2f} sameC={row['frac_steer_same_concept']:.2f} "
            f"n={row['n']}",
            flush=True,
        )
    print("ALL DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
