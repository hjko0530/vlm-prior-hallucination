#!/usr/bin/env python3
"""Merge shard_* pair_results.jsonl and write full-grid summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_visual_counterfact_isolate_vc_family_clear_high import (  # noqa: E402
    FAMILY_LEVELS,
    summarize,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_shards", type=int, default=2)
    p.add_argument("--splits", nargs="+", default=["color", "size"])
    p.add_argument(
        "--families",
        nargs="+",
        default=["noise", "blur", "pad"],
    )
    args = p.parse_args()

    rows = []
    for sid in range(args.num_shards):
        path = args.out_dir / f"shard_{sid}" / "pair_results.jsonl"
        if not path.exists():
            raise SystemExit(f"missing shard file: {path}")
        n = 0
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                n += 1
        print(f"loaded shard_{sid}: {n} rows from {path}", flush=True)

    merged = args.out_dir / "pair_results.jsonl"
    with merged.open("w") as fout:
        for r in rows:
            fout.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows → {merged}", flush=True)

    # merge run_config
    cfgs = []
    for sid in range(args.num_shards):
        cfg_path = args.out_dir / f"shard_{sid}" / "run_config.json"
        if cfg_path.exists():
            cfgs.append(json.loads(cfg_path.read_text()))
    if cfgs:
        merged_cfg = dict(cfgs[0])
        merged_cfg["shards"] = cfgs
        merged_cfg["n_rows_merged"] = len(rows)
        merged_cfg["splits_merged"] = {
            s: {
                "n": len(
                    {
                        (r["split"], r["row_idx"])
                        for r in rows
                        if r.get("split") == s and not r.get("error")
                    }
                )
            }
            for s in args.splits
        }
        (args.out_dir / "run_config.json").write_text(json.dumps(merged_cfg, indent=2))

    summarize(rows, args.out_dir, args.splits, args.families)
    print("MERGE DONE", args.out_dir, flush=True)
    print("family_levels:", {k: FAMILY_LEVELS[k] for k in args.families}, flush=True)


if __name__ == "__main__":
    main()
