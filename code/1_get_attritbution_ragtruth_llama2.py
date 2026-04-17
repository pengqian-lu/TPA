import os
import sys
# Ensure the path below points to the directory containing the modified transformers code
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
# Configuration and Argument Parsing (unchanged)
# ============================================================================
parser = argparse.ArgumentParser(description="Llama model built-in attribution analysis (batch processing version)")
parser.add_argument("--model_name", type=str, default="llama-2-7b-chat",
                    choices=["llama-2-7b-chat", "llama-2-13b-chat", "mistral-7B-instruct"],
                    help="Select the model to use")
parser.add_argument("--max_response_tokens", type=int, default=100000, 
                    help="Maximum number of response tokens to analyze")
parser.add_argument("--num_processes", type=int, default=4, help="Total number of processes")
parser.add_argument("--process_id", type=int, default=1, help="Current process ID (starting from 0)")
parser.add_argument("--output_dir", type=str, default="./attribution_results", help="Output directory for CSV files")

try:
    import argcomplete
    argcomplete.autocomplete(parser)
except ImportError:
    pass

args = parser.parse_args()

# ============================================================================
# Utility Functions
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
    else:
        query = prompt
        rag = ""
    return query, rag

def load_and_split_dataset(model_name: str, num_processes: int, process_id: int) -> pd.DataFrame:
    print("="*80)
    print("Loading and splitting dataset...")
    print("="*80)
    source_path = "../dataset/source_info.jsonl"
    source_data = [json.loads(line) for line in open(source_path, 'r', encoding='utf-8')]
    source_df = pd.DataFrame(source_data)

    response_path = "../dataset/response_with_llama3_8b.jsonl"
    response_data = [json.loads(line) for line in open(response_path, 'r', encoding='utf-8')]
    response_df = pd.DataFrame(response_data)

    merged_df = response_df.merge(source_df[['source_id', 'prompt', 'source']], on='source_id', how='left')
    merged_df = merged_df[merged_df['model'] == model_name].copy()
    merged_df['hallucination_label'] = merged_df['labels'].apply(lambda x: 0 if not x else 1)
    
    query_rag_pairs = merged_df.apply(extract_query_rag, axis=1, result_type='expand')
    merged_df[['query', 'rag']] = query_rag_pairs
    
    chunk_size = len(merged_df) // num_processes
    start_index = process_id * chunk_size
    end_index = (process_id + 1) * chunk_size if process_id != num_processes - 1 else len(merged_df)
    
    process_data = merged_df.iloc[start_index:end_index]
    print(f"Process {process_id}/{num_processes}: Processing {len(process_data)} samples from index {start_index} to {end_index-1}.")
    return process_data

def get_token_indices(full_text: str, substring: str, offset_mapping: List[Tuple[int, int]]) -> List[int]:
    if not substring or not substring.strip():
        return []
    
    # Note: find() searches from the beginning. If a word from Response appears in Prompt, it will match incorrectly!
    # However, we keep this function for finding query and rag (they are at the beginning, so it's fine)
    char_start = full_text.find(substring)
    if char_start == -1:
        substring = substring.strip()
        char_start = full_text.find(substring)
        if char_start == -1:
            return []
    
    char_end = char_start + len(substring)

    token_start, token_end = -1, -1
    for i, (start, end) in enumerate(offset_mapping):
        if token_start == -1 and end > char_start:
            token_start = i
        if start < char_end:
            token_end = i
            
    if token_start == -1 or token_end == -1 or token_start > token_end:
        return []
        
    return list(range(token_start, token_end + 1))

# ============================================================================
# Main Processing Logic
# ============================================================================
def main():
    set_seed(42)

    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.join(args.output_dir, f"attribution_feature_{args.model_name}_proc_{args.process_id}.csv")
    
    processed_ids = set()
    if os.path.exists(output_filename):
        try:
            df_existing = pd.read_csv(output_filename, usecols=['source_id'], dtype={'source_id': str})
            processed_ids = set(df_existing['source_id'].unique())
            print(f"Found {len(processed_ids)} already processed source_ids in {output_filename}.")
        except Exception as e:
            print(f"Warning: Failed to read existing CSV file {output_filename}: {e}. Will restart from scratch.")

    process_df = load_and_split_dataset(args.model_name, args.num_processes, args.process_id)
    
    process_df['source_id'] = process_df['source_id'].astype(str)
    original_count = len(process_df)
    process_df = process_df[~process_df['source_id'].isin(processed_ids)]
    print(f"After filtering, process {args.process_id} has {len(process_df)} / {original_count} new samples to process.")
    
    if process_df.empty:
        print(f"All samples for process {args.process_id} have been processed.")
        return

    print("\n" + "="*80)
    print("Loading model...")
    print("="*80)
    model_id_map = {
        "llama-2-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
        "llama-3-8b-instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
        "llama-2-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
        "mistral-7B-instruct": "mistralai/Mistral-7B-Instruct-v0.2"
    }
    model_id = model_id_map[args.model_name]
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float32, 
        device_map="auto", 
        attn_implementation="eager"
    )
    device = model.device

    print("\n" + "="*80)
    print(f"Starting to process {len(process_df)} samples...")
    print("="*80)

    csv_header = ['source_id', 'split', 'hallucination_label', 'token_index', 'token_str', 'chosen_token_prob', 
                  'initial_prob', 'ln_contrib', 'ffn_contrib', 'query_contrib', 'rag_contrib', 
                  'past_contrib', 'self_contrib']
    
    file_exists = os.path.exists(output_filename)
    with open(output_filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_header)
        if not file_exists:
            writer.writeheader()

        for index, row in tqdm(process_df.iterrows(), total=len(process_df), desc=f"Process {args.process_id}"):
            set_seed(int(row['source_id']))
            
            try:
                # --- Text concatenation ---
                messages = [{"role": "user", "content": row['prompt']}]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                full_input_text = prompt_text + row['response']
                
                # --- Tokenization ---
                tokenization_output = tokenizer(full_input_text, return_tensors="pt", return_offsets_mapping=True)
                input_ids = tokenization_output.input_ids.to(device)
                offset_mapping = tokenization_output.offset_mapping.squeeze(0).tolist()

                # --- Index lookup (Query & RAG) ---
                query_idx = get_token_indices(full_input_text, row['query'], offset_mapping)
                rag_idx = get_token_indices(full_input_text, row['rag'], offset_mapping)

                # --- 🛑 Key modification: New logic for calculating prompt_len ---
                # Don't use get_token_indices(response), because find() will match content in Prompt
                # We directly find the token position corresponding to the end of Prompt text
                prompt_char_len = len(prompt_text)
                prompt_len = 0
                for i, (start, end) in enumerate(offset_mapping):
                    if start >= prompt_char_len:
                        prompt_len = i
                        break
                # Fallback: If not found (e.g., exact alignment or other cases), estimate by subtracting response token length from input_ids length, or raise error
                if prompt_len == 0:
                     # Fallback approach: Find the first token where start < prompt_char_len but end > prompt_char_len (boundary crossing)
                     # Or directly determine by tokenizing prompt_text separately
                     prompt_only_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True).input_ids
                     prompt_len = prompt_only_ids.shape[1]
                     # Mistral sometimes has offset issues, but this length calculation is usually more reliable than find()
                
                # Calculate response indices (from prompt_len to the end)
                response_idx = list(range(prompt_len, input_ids.shape[1]))

                # ===================================================================
                # ▼▼▼ Diagnostic Print Section (DIAGNOSTIC BLOCK) ▼▼▼
                # ===================================================================
                # Only print for the first sample or specific error samples
                # ===================================================================

                max_tokens = min(args.max_response_tokens, len(response_idx))
                response_idx_to_analyze = response_idx[:max_tokens]

                # --- Teacher Forcing ---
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

                if results_to_write:
                    writer.writerows(results_to_write)
                
                del input_ids, offset_mapping, prompt_ids, outputs, past_key_values, attribution_result
                if 'current_input_ids' in locals(): del current_input_ids
                if 'target_token_id' in locals(): del target_token_id
                
                gc.collect()
                torch.cuda.empty_cache()
                

            except Exception as e:
                tqdm.write(f"\nError: An error occurred while processing source_id {row['source_id']}: {e}")
                import traceback
                traceback.print_exc()
                gc.collect()
                torch.cuda.empty_cache()
                sys.exit(1)
                
    print(f"\n✅ Process {args.process_id} completed! Results saved to {output_filename}")

if __name__ == "__main__":
    main()