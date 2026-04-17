#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3 stage 4 — sync hallucination_label column into all downstream CSVs
=========================================================================

Source of truth: `labels` field in the Stage 1 JSONLs
(`qwen3_outputs/stage1/response_with_qwen3_8b{,_train}.jsonl`).

This script reads the JSONLs and overwrites the `hallucination_label` column
in the token-level attribution CSVs:

  qwen3_outputs/stage5/attribution_feature_qwen3-8b*.csv

Run this whenever the JSONL labels change (e.g. swapping to a different judge).

Usage:
  python qwen3_4_postprocess_labels.py
  python qwen3_4_postprocess_labels.py --dry-run
"""

import argparse
import csv
import glob
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

THIS = Path(__file__).resolve()
ROOT = THIS.parent


def derive_label(labels_field) -> int:
    return 0 if not labels_field else 1


def load_jsonl_labels(jsonl_path: Path) -> dict:
    if not jsonl_path.exists():
        sys.exit(f"[ERROR] JSONL not found: {jsonl_path}")
    sid_to_label = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid_to_label[str(row["source_id"])] = derive_label(row.get("labels"))
    return sid_to_label


def process_csv(csv_path: Path, sid_to_label: dict, dry_run: bool) -> None:
    if not csv_path.exists():
        print(f"[skip] {csv_path.name} — file not found")
        return
    print(f"\n[info] processing {csv_path.name}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if "hallucination_label" not in fieldnames:
            sys.exit(f"[ERROR] {csv_path.name} has no hallucination_label column")
        if "source_id" not in fieldnames:
            sys.exit(f"[ERROR] {csv_path.name} has no source_id column")
        all_rows = list(reader)

    total = len(all_rows)
    before = Counter(r["hallucination_label"] for r in all_rows)
    print(f"[info] rows = {total}, label dist BEFORE = {dict(before)}")

    missing_sids = {r["source_id"] for r in all_rows if r["source_id"] not in sid_to_label}
    if missing_sids:
        sys.exit(
            f"[ERROR] {len(missing_sids)} source_ids in CSV have no JSONL label; "
            f"first 5 = {list(missing_sids)[:5]}"
        )

    changed = 0
    for r in all_rows:
        new_lbl = str(sid_to_label[r["source_id"]])
        if r["hallucination_label"] != new_lbl:
            r["hallucination_label"] = new_lbl
            changed += 1

    after = Counter(r["hallucination_label"] for r in all_rows)
    print(f"[info] label dist AFTER  = {dict(after)}")
    print(f"[info] rows changed     = {changed}/{total}")

    if dry_run:
        print(f"[dry-run] would write {csv_path}")
        return

    csv_bak = csv_path.with_suffix(".csv.bak")
    if not csv_bak.exists():
        shutil.copy2(csv_path, csv_bak)
        print(f"[info] backup -> {csv_bak.name}")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[info] wrote {csv_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without touching files.",
    )
    args = parser.parse_args()

    test_jsonl = ROOT / "qwen3_outputs" / "stage1" / "response_with_qwen3_8b.jsonl"
    train_jsonl = ROOT / "qwen3_outputs" / "stage1" / "response_with_qwen3_8b_train.jsonl"
    sid_to_label = {}
    sid_to_label.update(load_jsonl_labels(test_jsonl))
    sid_to_label.update(load_jsonl_labels(train_jsonl))
    print(f"[info] total JSONL labels = {len(sid_to_label)}, "
          f"dist = {dict(Counter(sid_to_label.values()))}")

    stage5 = ROOT / "qwen3_outputs" / "stage5"
    targets = sorted(Path(p) for p in glob.glob(str(stage5 / "attribution_feature_qwen3-8b*.csv")))
    for t in targets:
        process_csv(Path(t), sid_to_label, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
