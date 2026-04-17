import os
import sys
# Point this at the patched transformers-4.56.1 fork shipped with this repo.
sys.path.insert(0, '../transformers-4.56.1/src')

import numpy as np
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import json
import argparse
from typing import List, Tuple
import gc
from tqdm import tqdm
import csv
import traceback

# ============================================================================
# Config and CLI
# ============================================================================
parser = argparse.ArgumentParser(description="Llama-3-8B built-in attribution analysis (batched)")
parser.add_argument("--max_response_tokens", type=int, default=100000,
                    help="Analyse at most the first N response tokens")
parser.add_argument("--num_processes", type=int, default=2, help="Total number of parallel processes")
parser.add_argument("--process_id", type=int, default=1, help="ID of this process (0-based)")
parser.add_argument("--output_dir", type=str, default="./attribution_results", help="Directory for output CSV files")

try:
    import argcomplete
    argcomplete.autocomplete(parser)
except ImportError:
    pass

args = parser.parse_args()

# ============================================================================
# Utility functions
# ============================================================================
def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def extract_query_rag(row: pd.Series) -> Tuple[str, str]:
    """Split the prompt into (query, rag) according to the data source."""
    prompt = row.get('prompt', '')
    source = row.get('source', '')

    if source in ['CNN/DM', 'Recent News']:
        colon_idx = prompt.find(':')
        query = prompt[:colon_idx + 1] if colon_idx != -1 else prompt
        rag = prompt[colon_idx + 1:] if colon_idx != -1 else ""
    elif source == 'MARCO':
        split_text = "Bear in mind that your response should be strictly based on the following three passages:"
        split_idx = prompt.find(split_text)
        query = prompt[:split_idx + len(split_text)] if split_idx != -1 else prompt
        rag = prompt[split_idx + len(split_text):] if split_idx != -1 else ""
    elif source == 'Yelp':
        split_text = "Don't make up information."
        split_idx = prompt.find(split_text)
        query = prompt[:split_idx + len(split_text)] if split_idx != -1 else prompt
        rag = prompt[split_idx + len(split_text):] if split_idx != -1 else ""
    else:
        query = prompt
        rag = ""
    return query, rag

def load_and_split_dataset(num_processes: int, process_id: int) -> pd.DataFrame:
    """Load the RAGTruth corpus, join prompts and responses, and shard by process id.

    LLaMA-3-8B uses Strategy B (20-fold cross-validation on the test set only),
    so we load only the 450 test-set LLaMA-3-8B responses from the shipped
    dataset file. There is no train-set attribution for LLaMA-3-8B.
    """
    print("="*80)
    print("Loading and sharding the dataset...")
    print("="*80)

    source_path = "../dataset/source_info.jsonl"
    response_path = "../dataset/response_with_llama3_8b.jsonl"
    model_name_to_process = "llama-3-8b-instruct"

    print(f"Source prompt path  : {source_path}")
    print(f"Model response path : {response_path}")

    try:
        source_data = [json.loads(line) for line in open(source_path, 'r', encoding='utf-8')]
        source_df = pd.DataFrame(source_data)
        source_df['source_id'] = source_df['source_id'].astype(str)
    except FileNotFoundError:
        print(f"Error: source file not found: {source_path}")
        sys.exit(1)

    try:
        response_data = [json.loads(line) for line in open(response_path, 'r', encoding='utf-8')]
        response_df = pd.DataFrame(response_data)
        response_df['source_id'] = response_df['source_id'].astype(str)
    except FileNotFoundError:
        print(f"Error: response file not found: {response_path}")
        sys.exit(1)

    merged_df = response_df.merge(source_df[['source_id', 'prompt', 'source']], on='source_id', how='left')
    merged_df = merged_df[merged_df['model'] == model_name_to_process].copy()

    if merged_df.empty:
        print(f"Warning: no records for model '{model_name_to_process}' in {response_path}.")
        return pd.DataFrame()

    # LLaMA-3-8B uses Strategy B: test-set cross-validation only, no train data.
    merged_df = merged_df[merged_df['split'] == 'test'].copy()
    print(f"Filtered to test split only: {len(merged_df)} LLaMA-3-8B test responses.")

    merged_df['hallucination_label'] = merged_df['labels'].apply(lambda x: 0 if not x else 1)
    query_rag_pairs = merged_df.apply(extract_query_rag, axis=1, result_type='expand')
    merged_df[['query', 'rag']] = query_rag_pairs

    chunk_size = len(merged_df) // num_processes
    start_index = process_id * chunk_size
    end_index = (process_id + 1) * chunk_size if process_id != num_processes - 1 else len(merged_df)

    process_data = merged_df.iloc[start_index:end_index]
    print(f"Process {process_id}/{num_processes}: handling {len(process_data)} samples (indices {start_index} .. {end_index-1}).")
    return process_data


def get_token_indices(full_text: str, substring: str, offset_mapping: List[Tuple[int, int]], rag_idx: List[int] = None) -> List[int]:
    """Locate a character-level substring and return the matching token index range."""
    if not substring or not substring.strip(): return []

    search_start_char = 0
    if rag_idx is not None and len(rag_idx) > 0:
        max_rag_token_idx = max(rag_idx)
        if max_rag_token_idx < len(offset_mapping):
            search_start_char = offset_mapping[max_rag_token_idx][1]

    char_start = full_text.find(substring, search_start_char)
    if char_start == -1:
        substring = substring.strip()
        char_start = full_text.find(substring, search_start_char)
        if char_start == -1: return []

    char_end = char_start + len(substring)
    token_start, token_end = -1, -1

    for i, (start, end) in enumerate(offset_mapping):
        if token_start == -1 and end > char_start:
            token_start = i
        if start < char_end:
            token_end = i

    if token_start == -1 or token_end == -1 or token_start > token_end: return []

    if rag_idx is not None and len(rag_idx) > 0:
        max_rag_idx = max(rag_idx)
        if token_start <= max_rag_idx:
            return []

    return list(range(token_start, token_end + 1))

# ============================================================================
# Main processing loop
# ============================================================================
def main():
    set_seed(42)

    # --- 1. Initialisation ---
    MODEL_NAME = "llama-3-8b-instruct"
    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.join(args.output_dir, f"attribution_feature_{MODEL_NAME}_proc_{args.process_id}.csv")

    # Resume support: load already-processed source_ids from any existing CSV.
    processed_ids = set()
    if os.path.exists(output_filename):
        try:
            df_existing = pd.read_csv(output_filename, index_col=False)
            processed_ids = set(df_existing['source_id'].unique())
            processed_ids = set([str(each) for each in processed_ids])
            print(f"Found {len(processed_ids)} already-processed source_id(s) in {output_filename}.")
        except Exception as e:
            print(f"Warning: failed to read existing CSV {output_filename}: {e}. Restarting from scratch.")

    # --- 2. Load dataset and model ---
    process_df = load_and_split_dataset(args.num_processes, args.process_id)

    # Resume support: drop samples that are already in the output CSV.
    if not process_df.empty:
        process_df['source_id'] = process_df['source_id'].astype(str)
        original_count = len(process_df)
        process_df = process_df[~process_df['source_id'].isin(processed_ids)]
        print(f"After filtering, process {args.process_id} has {len(process_df)} / {original_count} new samples to process.")

    if process_df.empty:
        print(f"Process {args.process_id} has no remaining work. Exiting.")
        return

    print("\n" + "="*80)
    print("Loading the Llama-3-8B-Instruct model...")
    print("="*80)
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    print(f"Model ID: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager"
    )
    device = model.device
    print(f"Model loaded on device: {device}")

    # --- 3. Batch processing loop ---
    print("\n" + "="*80)
    print(f"Processing {len(process_df)} samples...")
    print("="*80)

    csv_header = ['source_id', 'split', 'hallucination_label', 'token_index', 'token_id', 'token_str', 'chosen_token_prob',
                  'initial_prob', 'ln_contrib', 'ffn_contrib', 'query_contrib', 'rag_contrib',
                  'past_contrib', 'self_contrib']

    file_exists_and_not_empty = os.path.exists(output_filename) and os.path.getsize(output_filename) > 0
    with open(output_filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_header)
        if not file_exists_and_not_empty:
            writer.writeheader()
        try:
            for index, row in tqdm(process_df.iterrows(), total=len(process_df), desc=f"proc {args.process_id}"):
                set_seed(int(row['source_id']))
                # Prepare one sample
                messages = [{"role": "user", "content": row['prompt']}]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                full_input_text = prompt_text + row['response']

                # TODO: these source_ids hit a known bug in this pipeline (still under investigation).
                # Skipping them so the rest of the run completes; revisit before final release.
                if int(row['source_id']) in [12234, 12218, 12183, 15433, 15443, 15545, 12202, 12208, 12212]:
                    continue
                print(f"id is {int(row['source_id'])}")
                print('--------------------------------')
                print('source_id:', int(row['source_id']))
                print('---------------------------------')
                tokenization_output = tokenizer(full_input_text, return_tensors="pt", return_offsets_mapping=True)
                input_ids = tokenization_output.input_ids.to(device)
                offset_mapping = tokenization_output.offset_mapping.squeeze(0).tolist()


                query_idx = get_token_indices(full_input_text, row['query'], offset_mapping)
                rag_idx = get_token_indices(full_input_text, row['rag'], offset_mapping)

                response_idx = get_token_indices(full_input_text, row['response'], offset_mapping, rag_idx)

                prompt_len = response_idx[0]
                if prompt_len == input_ids.shape[1]:
                    tqdm.write(f"Warning: skipping source_id {row['source_id']} because the prompt covers the entire input.")
                    continue

                max_tokens = min(args.max_response_tokens, len(response_idx))
                response_idx_to_analyze = response_idx[:max_tokens]

                # Teacher-forcing attribution
                prompt_ids = input_ids[:, :prompt_len]
                with torch.no_grad():
                    outputs = model(input_ids=prompt_ids, use_cache=True)
                    past_key_values = outputs.past_key_values

                results_to_write = []
                for i in range(len(response_idx_to_analyze)):
                    current_pos = response_idx_to_analyze[i]
                    if (current_pos + 1) >= input_ids.shape[1]: break

                    current_input_ids = input_ids[:, current_pos:current_pos+1]
                    target_token_id = input_ids[0, current_pos + 1]

                    with torch.no_grad():
                        attribution_result = model(
                            input_ids=current_input_ids,
                            past_key_values=past_key_values,
                            use_cache=True,
                            run_attribution=True,
                            target_token_id=target_token_id,
                            query_idx=query_idx,
                            rag_idx=rag_idx,
                            prompt_len=prompt_len
                        )
                    past_key_values = attribution_result['past_key_values']

                    # Build the CSV row
                    contribs = attribution_result['contributions']
                    token_data = {
                        'source_id': row['source_id'],
                        'split': row['split'],
                        'hallucination_label': row['hallucination_label'],
                        'token_index': i,
                        'token_id': target_token_id.item(),
                        'token_str': tokenizer.decode(target_token_id).replace('\n', '\\n').replace('\r', '\\r'),
                        'chosen_token_prob': round(attribution_result['final_prob_direct'], 6),
                        'initial_prob': round(contribs.get('initial_prob', 0.0), 6),
                        'ln_contrib': round(contribs.get('ln_contrib', 0.0), 6),
                        'ffn_contrib': round(contribs.get('ffn_contrib', 0.0), 6),
                        'query_contrib': round(contribs.get('query_contrib', 0.0), 6),
                        'rag_contrib': round(contribs.get('rag_contrib', 0.0), 6),
                        'past_contrib': round(contribs.get('past_contrib', 0.0), 6),
                        'self_contrib': round(contribs.get('self_contrib', 0.0), 6)
                    }
                    results_to_write.append(token_data)

                # Flush CSV and clean up memory.
                if results_to_write:
                    writer.writerows(results_to_write)

                del input_ids, offset_mapping, prompt_ids, outputs, past_key_values, attribution_result
                if 'current_input_ids' in locals(): del current_input_ids
                if 'target_token_id' in locals(): del target_token_id

                gc.collect()
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
            print(f"id is {int(row['source_id'])}")
    print(f"\nProcess {args.process_id} complete. Results saved to {output_filename}")


if __name__ == "__main__":
    main()
