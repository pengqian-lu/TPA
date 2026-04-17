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
from typing import List, Tuple, Dict
import gc
from tqdm import tqdm
import csv

# ============================================================================
# Config and CLI
# ============================================================================
parser = argparse.ArgumentParser(description="Llama built-in attribution analysis (batched) - Dolly dataset adapter")
parser.add_argument("--model_name", type=str, default="llama-2-7b-chat",
                    choices=["llama-2-7b-chat", "llama-2-13b-chat"],
                    help="Model to use")
parser.add_argument("--max_response_tokens", type=int, default=100000,
                    help="Analyse at most the first N response tokens")
parser.add_argument("--num_processes", type=int, default=1, help="Total number of parallel processes")
parser.add_argument("--process_id", type=int, default=0, help="ID of this process (0-based)")
parser.add_argument("--output_dir", type=str, default="./attribution_results_dolly", help="Directory for output CSV files")

# Optional bash completion
try:
    import argcomplete
    argcomplete.autocomplete(parser)
except ImportError:
    pass

args = parser.parse_args()

# ============================================================================
# Utility functions (extract_query_rag extended for Dolly)
# ============================================================================
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def extract_query_rag(row: pd.Series) -> Tuple[str, str]:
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
    # Dolly-specific parsing: split on the instruction banner.
    elif source == 'Dolly':
        split_text = "Bear in mind that your response should be strictly based on the following content:"
        split_idx = prompt.find(split_text)
        if split_idx != -1:
            # query = instruction + question up to and including the separator
            query = prompt[:split_idx + len(split_text)]
            # rag = everything after the separator (the grounding context)
            rag = prompt[split_idx + len(split_text):]
        else:
            # Fallback when the separator is missing.
            query = prompt
            rag = ""
    else:
        # Fallback: without an explicit separator, treat the whole prompt as the query.
        query = prompt
        rag = ""
        
    return query, rag

def load_and_split_dataset(model_name: str, num_processes: int, process_id: int) -> pd.DataFrame:
    print("="*80)
    print("Loading and sharding the Dolly dataset...")
    print("="*80)

    source_path = "../dataset/source_info_dolly.jsonl"
    try:
        with open(source_path, 'r', encoding='utf-8') as f:
            source_data = [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"Error: Dolly source file not found: {source_path}")
        sys.exit(1)
    source_df = pd.DataFrame(source_data)

    response_path = "../dataset/response_dolly.jsonl"
    try:
        with open(response_path, 'r', encoding='utf-8') as f:
            response_data = [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"Error: Dolly response file not found: {response_path}")
        sys.exit(1)
    response_df = pd.DataFrame(response_data)

    # Merge and filter to the requested model.
    merged_df = response_df.merge(source_df[['source_id', 'prompt', 'source']], on='source_id', how='left')
    merged_df = merged_df[merged_df['model'] == model_name].copy()

    # Dolly uses the same label convention as RAGTruth: empty list = 0, non-empty = 1.
    merged_df['hallucination_label'] = merged_df['labels'].apply(lambda x: 0 if not x else 1)

    # Extract query/rag spans from the prompt.
    query_rag_pairs = merged_df.apply(extract_query_rag, axis=1, result_type='expand')
    merged_df[['query', 'rag']] = query_rag_pairs

    # Shard.
    chunk_size = len(merged_df) // num_processes
    start_index = process_id * chunk_size
    end_index = (process_id + 1) * chunk_size if process_id != num_processes - 1 else len(merged_df)

    process_data = merged_df.iloc[start_index:end_index]
    print(f"Process {process_id}/{num_processes}: handling {len(process_data)} samples (indices {start_index} .. {end_index-1}).")
    return process_data


def get_token_indices(full_text: str, substring: str, offset_mapping: List[Tuple[int, int]], rag_idx: List[int] = None) -> List[int]:
    """Locate a character-level substring and return the matching token index range."""
    if not substring or not substring.strip(): return []

    # If rag_idx is provided, we are searching for the response; restrict the
    # substring search to the region after the last rag token.
    search_start_char = 0
    if rag_idx is not None and len(rag_idx) > 0:
        max_rag_token_idx = max(rag_idx)
        if max_rag_token_idx < len(offset_mapping):
            search_start_char = offset_mapping[max_rag_token_idx][1]

    # Look up the substring in full_text starting from search_start_char.
    char_start = full_text.find(substring, search_start_char)
    if char_start == -1:
        substring = substring.strip()
        char_start = full_text.find(substring, search_start_char)
        if char_start == -1: return []

    char_end = char_start + len(substring)
    token_start, token_end = -1, -1

    # Walk offset_mapping to find token indices.
    for i, (start, end) in enumerate(offset_mapping):
        # First token whose end exceeds char_start is the starting token.
        if token_start == -1 and end > char_start:
            token_start = i
        # Last token whose start is before char_end is the ending token.
        if start < char_end:
            token_end = i

    if token_start == -1 or token_end == -1 or token_start > token_end: return []

    # Extra guard: when rag_idx is provided, ensure we are strictly past it.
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
    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.join(args.output_dir, f"attribution_feature_{args.model_name}_proc_{args.process_id}.csv")

    # Resume support: load already-processed source_ids from any existing CSV.
    processed_ids = set()
    if os.path.exists(output_filename):
        try:
            df_existing = pd.read_csv(output_filename, usecols=['source_id'], dtype={'source_id': str})
            processed_ids = set(df_existing['source_id'].astype(str).unique())
            print(f"Found {len(processed_ids)} already-processed source_id(s) in {output_filename}.")
        except Exception as e:
            print(f"Warning: failed to read existing CSV {output_filename}: {e}. Restarting from scratch.")

    # --- 2. Load dataset and model ---
    process_df = load_and_split_dataset(args.model_name, args.num_processes, args.process_id)

    # Resume support: drop samples that are already in the output CSV.
    process_df['source_id'] = process_df['source_id'].astype(str)
    original_count = len(process_df)
    process_df = process_df[~process_df['source_id'].isin(processed_ids)]
    print(f"After filtering, process {args.process_id} has {len(process_df)} / {original_count} new samples to process.")
    if process_df.empty:
        print(f"Process {args.process_id} has no remaining work. Exiting.")
        return

    print("\n" + "="*80)
    print("Loading model (patched Llama implementation)...")
    print("="*80)
    model_id_map = {
        "llama-2-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
        "llama-3-8b-instruct": "meta-llama/Llama-3-8b-instruct-hf",
        "llama-2-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
        'mistral-7B-instruct': 'mistralai/Mistral-7B-Instruct-v0.2'
    }
    model_id = model_id_map[args.model_name]
    print(f"Model ID: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        device_map="auto", 
        attn_implementation="eager"
    )
    device = model.device
    print(f"Model loaded on device: {device}")

    # --- 3. Batch processing loop ---
    print("\n" + "="*80)
    print(f"Processing {len(process_df)} samples...")
    print("="*80)

    csv_header = ['source_id', 'split', 'hallucination_label', 'token_index', 'token_str', 'chosen_token_prob', 
                  'initial_prob', 'ln_contrib', 'ffn_contrib', 'query_contrib', 'rag_contrib', 
                  'past_contrib', 'self_contrib']
    
    file_exists = os.path.exists(output_filename)
    with open(output_filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_header)
        if not file_exists:
            writer.writeheader()

        cnt = 0
        for index, row in tqdm(process_df.iterrows(), total=len(process_df), desc=f"proc {args.process_id}"):
            set_seed(int(row['source_id']))
            print(f"id is {int(row['source_id'])}")

            try:
                # --- a. Prepare one sample ---
                messages = [{"role": "user", "content": row['prompt']}]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                full_input_text = prompt_text + row['response']

                tokenization_output = tokenizer(full_input_text, return_tensors="pt", return_offsets_mapping=True)
                input_ids = tokenization_output.input_ids.to(device)
                offset_mapping = tokenization_output.offset_mapping.squeeze(0).tolist()

                query_idx = get_token_indices(full_input_text, row['query'], offset_mapping)
                rag_idx = get_token_indices(full_input_text, row['rag'], offset_mapping)
                response_idx = get_token_indices(full_input_text, row['response'], offset_mapping, rag_idx)

                if not response_idx:
                    print(f"Warning: skipping source_id {row['source_id']} because the response could not be mapped to tokens.")
                    continue

                prompt_len = response_idx[0]
                max_tokens = min(args.max_response_tokens, len(response_idx))
                response_idx_to_analyze = response_idx[:max_tokens]

                # --- b. Teacher-forcing attribution ---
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

                    # --- c. Build the CSV row ---
                    contribs = attribution_result['contributions']
                    token_data = {
                        'source_id': row['source_id'],
                        'split': row['split'],
                        'hallucination_label': row['hallucination_label'],
                        'token_index': i,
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

                # --- d. Flush CSV and clean up memory ---
                if results_to_write:
                    writer.writerows(results_to_write)

                del input_ids, offset_mapping, prompt_ids, outputs, past_key_values, attribution_result
                if 'current_input_ids' in locals(): del current_input_ids
                if 'target_token_id' in locals(): del target_token_id

                gc.collect()
                torch.cuda.empty_cache()

            except Exception as e:
                tqdm.write(f"\nError processing source_id {row['source_id']}: {e}")
                gc.collect()
                torch.cuda.empty_cache()
                continue

    print(f"\nProcess {args.process_id} complete. Results saved to {output_filename}")


if __name__ == "__main__":
    main()