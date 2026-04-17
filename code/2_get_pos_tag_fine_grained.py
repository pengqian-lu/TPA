import os
import sys
import numpy as np
import random
import pandas as pd
import json
import argparse
from tqdm import tqdm
import spacy
from transformers import AutoTokenizer
import glob

# ============================================================================
# Config
# ============================================================================
parser = argparse.ArgumentParser(description="POS tagging for attribution CSVs (Mistral-compatible)")
parser.add_argument("--model_name", type=str, default="mistral-7B-instruct",
                    choices=["llama-2-7b-chat", "llama-2-13b-chat", "llama-3-8b-instruct", "mistral-7B-instruct"],
                    help="Model whose attribution CSVs are being POS-tagged")
parser.add_argument("--dataset", type=str, default="ragtruth", choices=["ragtruth", "dolly"])
parser.add_argument("--source_path", type=str, default="../dataset/source_info.jsonl")
parser.add_argument("--response_path", type=str, default="../dataset/response_with_llama3_8b.jsonl")
parser.add_argument("--input_dir", type=str, default="./attribution_results")
parser.add_argument("--output_dir", type=str, default="./attribution_results")

args = parser.parse_args()

if args.dataset == "dolly":
    if args.input_dir == "./attribution_results": args.input_dir = "./attribution_results_dolly"
    if args.output_dir == "./attribution_results": args.output_dir = "./attribution_results_dolly"
    args.source_path = "../dataset/source_info_dolly.jsonl"
    args.response_path = "../dataset/response_dolly.jsonl"

# Load spaCy
try:
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
except ImportError:
    import spacy.cli
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

# ============================================================================
# Core POS assignment
# ============================================================================

def process_single_sample_fixed(row, tokenizer):
    """
    POS-tagging routine that works correctly on Mistral (and Llama).
    Rather than find()-ing the response substring (which collides with prompt
    content), we slice the response tokens by prompt length.
    """
    # 1. Build the full input text.
    messages = [{"role": "user", "content": row['prompt']}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_input_text = prompt_text + row['response']

    # 2. Tokenise.
    tokenization_output = tokenizer(full_input_text, return_tensors="pt", return_offsets_mapping=True)
    offset_mapping = tokenization_output.offset_mapping[0].tolist()

    # 3. Locate response tokens by character offset: any token whose start is
    # at or after the end of the prompt text belongs to the response.
    prompt_end_char_idx = len(prompt_text)

    response_token_indices = []
    for idx, (start, end) in enumerate(offset_mapping):
        if start >= prompt_end_char_idx:
            response_token_indices.append(idx)

    # Fallback: include boundary-crossing tokens if nothing matched.
    if not response_token_indices:
         for idx, (start, end) in enumerate(offset_mapping):
            if end > prompt_end_char_idx:
                response_token_indices.append(idx)

    # 4. Alignment (Shift 1).
    # attribution CSV token_index=0 corresponds to the SECOND response token
    # (the first target), so skip the first response token here.
    if len(response_token_indices) > 0:
        response_token_indices = response_token_indices[1:]
    else:
        return []

    # 5. spaCy analysis on the response.
    # Response starts at prompt_end_char_idx within full_input_text.
    response_start_char_idx = prompt_end_char_idx

    doc = nlp(row['response'])
    spacy_intervals = []
    for t in doc:
        # Absolute character coordinates inside full_input_text.
        abs_start = t.idx + response_start_char_idx
        abs_end = abs_start + len(t)
        spacy_intervals.append({
            'pos': t.pos_,
            'start': abs_start,
            'end': abs_end,
            'text': t.text
        })

    # 6. Assign a POS to every response token by maximum-overlap matching.
    results = []

    for global_token_idx in response_token_indices:
        t_start, t_end = offset_mapping[global_token_idx]

        # Empty token -> SPACE.
        if t_end <= t_start:
            results.append("SPACE")
            continue

        best_pos = "X"
        max_overlap = 0

        for s_item in spacy_intervals:
            # Overlap length between token span [t_start, t_end] and word span.
            intersect_start = max(t_start, s_item['start'])
            intersect_end = min(t_end, s_item['end'])
            overlap = max(0, intersect_end - intersect_start)

            if overlap > max_overlap:
                max_overlap = overlap
                best_pos = s_item['pos']

        # Fallbacks when no word overlaps.
        if max_overlap == 0:
            token_text = full_input_text[t_start:t_end]
            if not token_text.strip(): best_pos = "SPACE"
            elif all(c in ".?!,;:\"'()[]{}-" for c in token_text.strip()): best_pos = "PUNCT"

        results.append(best_pos)

    return results

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":

    print(f"=== Task: {args.model_name} | {args.dataset} ===")

    # 1. Load the ground-truth data.
    print("Loading raw data...")
    source_data = [json.loads(line) for line in open(args.source_path, 'r', encoding='utf-8')]
    source_df = pd.DataFrame(source_data)
    response_data = [json.loads(line) for line in open(args.response_path, 'r', encoding='utf-8')]
    response_df = pd.DataFrame(response_data)

    full_data_df = response_df.merge(source_df[['source_id', 'prompt', 'source']], on='source_id', how='left')
    full_data_df = full_data_df[full_data_df['model'] == args.model_name].copy()
    full_data_df['source_id'] = full_data_df['source_id'].astype(str)

    data_map = full_data_df.set_index('source_id').to_dict('index')

    # 2. Load tokenizer.
    model_id_map = {
        "llama-2-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
        "llama-3-8b-instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
        "llama-2-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
        "mistral-7B-instruct": 'mistralai/Mistral-7B-Instruct-v0.2'
    }
    tokenizer = AutoTokenizer.from_pretrained(model_id_map[args.model_name])

    # 3. Load attribution CSVs.
    file_pattern = os.path.join(args.input_dir, f"attribution_feature_{args.model_name}_proc_*.csv")
    csv_files = sorted(glob.glob(file_pattern))
    if not csv_files:
        raise ValueError("No attribution CSVs found")

    print("Merging attribution CSVs...")
    # Force source_id to str so later joins don't drop rows due to dtype.
    df_list = [pd.read_csv(f, dtype={'source_id': str}) for f in csv_files]
    full_df = pd.concat(df_list, ignore_index=True)

    print(f"Raw rows: {len(full_df)}")

    # Drop rows with an empty source_id (always malformed).
    full_df = full_df.dropna(subset=['source_id'])
    print(f"After dropping empty source_id: {len(full_df)}")

    # Ensure token_index is an integer so we can join on it cleanly.
    full_df['token_index'] = full_df['token_index'].astype(float).astype(int)

    unique_ids = full_df['source_id'].unique()
    global_pos_map = {}

    print("Computing POS tags...")

    for sid in tqdm(unique_ids):
        if sid not in data_map: continue

        pos_list = process_single_sample_fixed(data_map[sid], tokenizer)

        for idx, tag in enumerate(pos_list):
            global_pos_map[(sid, idx)] = tag

    print("Mapping POS tags onto the attribution rows...")

    # Index is (str, int).
    full_df.set_index(['source_id', 'token_index'], inplace=True)

    full_df['pos_tag'] = full_df.index.map(lambda x: global_pos_map.get(x, None))

    # Anything unmatched -> X.
    full_df['pos_tag'] = full_df['pos_tag'].fillna('X')

    full_df.reset_index(inplace=True)

    # Report the unmatched fraction.
    x_count = len(full_df[full_df['pos_tag'] == 'X'])
    print(f"Unmatched rows (X): {x_count} / {len(full_df)} ({x_count/len(full_df):.2%})")

    output_filename = os.path.join(args.output_dir, f"pos_tags_{args.model_name}.csv")
    out_cols = ['source_id', 'split', 'token_index', 'token_str', 'pos_tag']
    existing_cols = [c for c in out_cols if c in full_df.columns]

    full_df[existing_cols].to_csv(output_filename, index=False, encoding='utf-8')
    print(f"Done. Output: {output_filename}")
