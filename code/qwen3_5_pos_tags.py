#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 6 — POS tagging for Qwen3-8B attribution features
==========================================================

Adapts 2_get_pos_tag_fine_grained.py to Qwen3-8B.
Differences vs the original:
  * Uses Qwen/Qwen3-8B tokenizer
  * Chat template matches Stage 1: enable_thinking=False, no system prompt
  * Paths point at qwen3_outputs/stage5/ and qwen3_outputs/stage1/

Reads:
  dataset/source_info.jsonl
  qwen3_outputs/stage1/response_with_qwen3_8b.jsonl
  qwen3_outputs/stage5/attribution_feature_qwen3-8b_proc_0.csv

Writes:
  qwen3_outputs/stage5/pos_tags_qwen3-8b.csv
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm
from transformers import AutoTokenizer

THIS = Path(__file__).resolve()
ROOT = THIS.parent.parent
DATASET_DIR = ROOT / "dataset"
SOURCE_PATH = DATASET_DIR / "source_info.jsonl"
STAGE1_DIR = THIS.parent / "qwen3_outputs" / "stage1"
INPUT_DIR = THIS.parent / "qwen3_outputs" / "stage5"
OUTPUT_DIR = INPUT_DIR
MODEL_NAME = "qwen3-8b"
MODEL_ID = "Qwen/Qwen3-8B"

nlp = spacy.load("en_core_web_sm", disable=["ner"])


def process_single_sample_qwen3(row, tokenizer):
    messages = [{"role": "user", "content": row["prompt"]}]
    # Match Stage 1 generation settings exactly
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_input_text = prompt_text + row["response"]

    tok_out = tokenizer(
        full_input_text, return_tensors="pt", return_offsets_mapping=True
    )
    offset_mapping = tok_out.offset_mapping[0].tolist()

    prompt_end_char_idx = len(prompt_text)
    response_token_indices = [
        idx for idx, (s, e) in enumerate(offset_mapping) if s >= prompt_end_char_idx
    ]
    if not response_token_indices:
        response_token_indices = [
            idx for idx, (s, e) in enumerate(offset_mapping) if e > prompt_end_char_idx
        ]

    # Attribution CSV starts at the second generated token (shift 1)
    if len(response_token_indices) > 0:
        response_token_indices = response_token_indices[1:]
    else:
        return []

    response_start_char_idx = prompt_end_char_idx
    doc = nlp(row["response"])
    spacy_intervals = [
        {
            "pos": t.pos_,
            "start": t.idx + response_start_char_idx,
            "end": t.idx + response_start_char_idx + len(t),
            "text": t.text,
        }
        for t in doc
    ]

    results = []
    for global_token_idx in response_token_indices:
        t_start, t_end = offset_mapping[global_token_idx]
        if t_end <= t_start:
            results.append("SPACE")
            continue
        best_pos = "X"
        max_overlap = 0
        for s_item in spacy_intervals:
            inter_start = max(t_start, s_item["start"])
            inter_end = min(t_end, s_item["end"])
            overlap = max(0, inter_end - inter_start)
            if overlap > max_overlap:
                max_overlap = overlap
                best_pos = s_item["pos"]
        if max_overlap == 0:
            token_text = full_input_text[t_start:t_end]
            stripped = token_text.strip()
            if not stripped:
                best_pos = "SPACE"
            elif all(c in ".?!,;:\"'()[]{}-" for c in stripped):
                best_pos = "PUNCT"
        results.append(best_pos)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="POS tagging for Qwen3-8B attribution features")
    parser.add_argument(
        "--split", default="test", choices=["test", "train"],
        help="Which split to process (controls input JSONL / CSV paths and output name)",
    )
    args = parser.parse_args()

    if args.split == "train":
        response_path = STAGE1_DIR / "response_with_qwen3_8b_train.jsonl"
        csv_pattern = str(INPUT_DIR / f"attribution_feature_{MODEL_NAME}_train_proc_*.csv")
        out_name = f"pos_tags_{MODEL_NAME}_train.csv"
    else:
        response_path = STAGE1_DIR / "response_with_qwen3_8b.jsonl"
        csv_pattern = str(INPUT_DIR / f"attribution_feature_{MODEL_NAME}_proc_*.csv")
        out_name = f"pos_tags_{MODEL_NAME}.csv"

    print(f"=== Qwen3 POS tagging (split={args.split}) ===")
    print(f"response  : {response_path}")
    print(f"csv pattern: {csv_pattern}")

    print("Loading source & response data ...")
    source_rows = [json.loads(line) for line in SOURCE_PATH.open(encoding="utf-8")]
    source_df = pd.DataFrame(source_rows)
    response_rows = [json.loads(line) for line in response_path.open(encoding="utf-8")]
    response_df = pd.DataFrame(response_rows)

    full_df = response_df.merge(
        source_df[["source_id", "prompt", "source"]], on="source_id", how="left"
    )
    full_df["source_id"] = full_df["source_id"].astype(str)
    data_map = full_df.set_index("source_id").to_dict("index")
    print(f"Loaded {len(data_map)} Qwen3 responses")

    print("Loading Qwen3-8B tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    csv_files = sorted(glob.glob(csv_pattern))
    if not csv_files:
        sys.exit(f"No CSV matching {csv_pattern}")
    print(f"Loading attribution CSVs: {csv_files}")

    dfs = [pd.read_csv(f, dtype={"source_id": str}) for f in csv_files]
    attr_df = pd.concat(dfs, ignore_index=True)
    print(f"Raw rows: {len(attr_df)}")

    attr_df = attr_df.dropna(subset=["source_id"])
    attr_df["token_index"] = attr_df["token_index"].astype(float).astype(int)

    unique_ids = attr_df["source_id"].unique()
    print(f"Unique source_ids: {len(unique_ids)}")

    global_pos_map = {}
    print("Computing POS tags ...")
    for sid in tqdm(unique_ids):
        if sid not in data_map:
            continue
        pos_list = process_single_sample_qwen3(data_map[sid], tokenizer)
        for idx, tag in enumerate(pos_list):
            global_pos_map[(sid, idx)] = tag

    print("Mapping POS tags to attribution rows ...")
    attr_df.set_index(["source_id", "token_index"], inplace=True)
    attr_df["pos_tag"] = attr_df.index.map(
        lambda key: global_pos_map.get(key, None)
    )
    attr_df["pos_tag"] = attr_df["pos_tag"].fillna("X")
    attr_df.reset_index(inplace=True)

    x_count = int((attr_df["pos_tag"] == "X").sum())
    print(
        f"Unmatched (X) rows: {x_count} / {len(attr_df)} ({x_count/len(attr_df):.2%})"
    )

    out_path = OUTPUT_DIR / out_name
    out_cols = ["source_id", "split", "token_index", "token_str", "pos_tag"]
    existing_cols = [c for c in out_cols if c in attr_df.columns]
    attr_df[existing_cols].to_csv(out_path, index=False, encoding="utf-8")
    print(f"Written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
