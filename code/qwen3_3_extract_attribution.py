#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 5 — Qwen3-8B attribution extraction for RAGTruth
=======================================================

Walks the 450-test-subset RAGTruth responses (either LLaMA-3-8B reference or
Qwen3-8B fresh generation) through the patched Qwen3 forward pass and writes
per-response-token 7-source attributions to CSV in the paper's schema.

This script is modeled directly on `1_get_attritbution_ragtruth_llama2.py`
(the original paper's stage-1 driver) and reuses the same `transformers-4.56.1/`
fork; the TPA attribution patches live in `modeling_qwen3.py` alongside the
existing `modeling_llama.py` patches.

Key settings (all tied to DECISIONS.md):
  - Model: Qwen/Qwen3-8B
  - dtype: float32
  - attn_implementation: "eager" (required to materialize attn_weights)
  - Chat template: single user message, `add_generation_prompt=True`,
    `enable_thinking=False` — NO system prompt (Qwen3 native)
  - Per-response-token TF attribution loop (prefill prompt → per-token forward
    with past_key_values)

CLI:
  python extract_attribution_qwen3.py              # full 450-sample run
  python extract_attribution_qwen3.py --smoke 1    # 1 sample, 1 token (sanity)
  python extract_attribution_qwen3.py --smoke 5    # 5 samples for quick check
  python extract_attribution_qwen3.py --gpu 1      # select CUDA device
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---- Force our Qwen3 fork to take precedence over the pip-installed one ----
THIS_FILE = Path(__file__).resolve()
FORK_SRC = THIS_FILE.parent.parent / "transformers-4.56.1" / "src"
if not FORK_SRC.is_dir():
    raise RuntimeError(f"Fork src not found at {FORK_SRC}")
sys.path.insert(0, str(FORK_SRC))

# Re-import transformers in case it was already loaded from a wrong place
if "transformers" in sys.modules:
    # Purge any cached transformers modules so we get our fork
    purge = [name for name in list(sys.modules) if name == "transformers" or name.startswith("transformers.")]
    for name in purge:
        del sys.modules[name]

import transformers  # noqa: E402

assert Path(transformers.__file__).resolve().is_relative_to(FORK_SRC), (
    f"Expected transformers to load from {FORK_SRC}, got {transformers.__file__}"
)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# ============================================================================
# Paths & constants
# ============================================================================
PROJECT_ROOT = THIS_FILE.parent.parent
DATA_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = THIS_FILE.parent / "qwen3_outputs" / "stage5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_INFO_PATH = DATA_DIR / "source_info.jsonl"
REFERENCE_PATH = DATA_DIR / "response_with_llama3_8b.jsonl"
QWEN_RESPONSES_PATH = THIS_FILE.parent / "qwen3_outputs" / "stage1" / "response_with_qwen3_8b.jsonl"

HF_MODEL_ID = "Qwen/Qwen3-8B"
OUTPUT_MODEL_NAME = "qwen3-8b"

# Paper stage-1 CSV schema: 13 columns in this exact order
CSV_HEADER = [
    "source_id", "split", "hallucination_label", "token_index", "token_str",
    "chosen_token_prob", "initial_prob", "ln_contrib", "ffn_contrib",
    "query_contrib", "rag_contrib", "past_contrib", "self_contrib",
]

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("qwen3_attrib")


# ============================================================================
# query/rag extraction — EXACT copy from paper stage 1 (DO NOT CHANGE)
# ============================================================================
def extract_query_rag(row: Dict[str, Any]) -> Tuple[str, str]:
    """Split a RAGTruth prompt into (query, rag) following paper `extract_query_rag`."""
    prompt = row.get("prompt", "")
    source = row.get("source", "")
    if source in ("CNN/DM", "Recent News"):
        colon_idx = prompt.find(":")
        query = prompt[: colon_idx + 1] if colon_idx != -1 else prompt
        rag = prompt[colon_idx + 1 :] if colon_idx != -1 else ""
    elif source == "MARCO":
        split_text = (
            "Bear in mind that your response should be strictly based "
            "on the following three passages:"
        )
        idx = prompt.find(split_text)
        query = prompt[: idx + len(split_text)] if idx != -1 else prompt
        rag = prompt[idx + len(split_text) :] if idx != -1 else ""
    elif source == "Yelp":
        split_text = "Don't make up information."
        idx = prompt.find(split_text)
        query = prompt[: idx + len(split_text)] if idx != -1 else prompt
        rag = prompt[idx + len(split_text) :] if idx != -1 else ""
    else:
        query = prompt
        rag = ""
    return query, rag


def get_token_indices(
    full_text: str, substring: str, offset_mapping: List[Tuple[int, int]]
) -> List[int]:
    """Find the token indices covering `substring` in `full_text`. Paper copy."""
    if not substring or not substring.strip():
        return []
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
# Data loading
# ============================================================================
def load_source_info() -> Dict[str, Dict[str, Any]]:
    logger.info("Loading source_info from %s", SOURCE_INFO_PATH)
    mapping: Dict[str, Dict[str, Any]] = {}
    with SOURCE_INFO_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                mapping[row["source_id"]] = row
    logger.info("Loaded %d source_info rows", len(mapping))
    return mapping


def load_qwen_or_reference_rows() -> List[Dict[str, Any]]:
    """
    Prefer the Qwen3-generated responses at qwen3_outputs/stage1/response_with_qwen3_8b.jsonl.
    Fallback to the reference LLaMA-3-8B 450-test subset (for smoke-testing the
    extraction pipeline before Qwen responses exist — in that fallback case the
    response_text is LLaMA-3-8B's, not Qwen3's, which only matters for the
    tokenization and is fine as a pipeline sanity check).
    """
    if QWEN_RESPONSES_PATH.exists():
        logger.info("Using Qwen3 responses at %s", QWEN_RESPONSES_PATH)
        rows: List[Dict[str, Any]] = []
        with QWEN_RESPONSES_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        logger.info("Loaded %d Qwen3 responses", len(rows))
        return rows

    logger.warning(
        "Qwen3 responses not found at %s — falling back to LLaMA-3-8B "
        "reference rows (this is ONLY valid for pipeline smoke test)",
        QWEN_RESPONSES_PATH,
    )
    rows = []
    with REFERENCE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("model") == "llama-3-8b-instruct":
                    rows.append(row)
    logger.info("Loaded %d reference llama-3-8b-instruct rows", len(rows))
    return rows


def derive_label(labels_field: Any) -> int:
    return 0 if not labels_field else 1


# ============================================================================
# Model loading (with the Qwen3 fork in sys.path)
# ============================================================================
def load_model_and_tokenizer(dtype_str: str):
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[dtype_str]

    logger.info("Loading tokenizer %s", HF_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading Qwen3-8B (dtype=%s, attn_implementation=eager)", dtype_str)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    logger.info("Model loaded on %s", model.device)

    # Sanity check: the model class MUST come from our fork, not the pip one.
    import inspect
    logger.info("Model class module: %s", type(model).__module__)
    import transformers.models.qwen3.modeling_qwen3 as _m
    fork_path = Path(_m.__file__).resolve()
    assert fork_path.is_relative_to(FORK_SRC), (
        f"Model was not loaded from the fork! Got {fork_path}"
    )
    # Sanity: the forward must accept `run_attribution` kwarg.  Use
    # inspect.signature (not __code__.co_varnames) because the forward is
    # wrapped by @check_model_inputs / @can_return_tuple / @auto_docstring.
    sig = inspect.signature(type(model).forward)
    assert "run_attribution" in sig.parameters, (
        "Qwen3ForCausalLM.forward does NOT have run_attribution kwarg — fork not loaded properly"
    )
    logger.info("Qwen3 fork with TPA patches confirmed loaded.")
    return model, tokenizer


# ============================================================================
# Per-sample attribution extraction
# ============================================================================
def process_one_sample(
    model,
    tokenizer,
    row: Dict[str, Any],
    source_info_row: Dict[str, Any],
    max_tokens_per_sample: int = 100000,
) -> List[Dict[str, Any]]:
    """Run TPA attribution over every response token of one sample. Returns rows for CSV."""
    query, rag = extract_query_rag(source_info_row)
    hallucination_label = derive_label(row.get("labels"))
    source_id = str(row["source_id"])
    split = row.get("split", "test")

    # Build the full input: chat template prompt + response.
    # Qwen3: single user message, no system, enable_thinking=False.
    messages = [{"role": "user", "content": source_info_row["prompt"]}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    full_input_text = prompt_text + row["response"]

    tok_out = tokenizer(
        full_input_text, return_tensors="pt", return_offsets_mapping=True
    )
    input_ids = tok_out.input_ids.to(model.device)
    offset_mapping = tok_out.offset_mapping.squeeze(0).tolist()

    # query/rag token indices in the full (prompt+response) sequence
    query_idx = get_token_indices(full_input_text, query, offset_mapping)
    rag_idx = get_token_indices(full_input_text, rag, offset_mapping)

    # prompt_len: first token whose offset start lies >= the prompt char length
    prompt_char_len = len(prompt_text)
    prompt_len = 0
    for i, (start, end) in enumerate(offset_mapping):
        if start >= prompt_char_len:
            prompt_len = i
            break
    if prompt_len == 0:
        # Fallback to independent tokenization of the prompt
        prompt_only_ids = tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=True
        ).input_ids
        prompt_len = prompt_only_ids.shape[1]

    response_idx = list(range(prompt_len, input_ids.shape[1]))
    if not response_idx:
        return []

    # Cap by user request (debugging / smoke test)
    max_tokens = min(max_tokens_per_sample, len(response_idx))
    response_idx_to_analyze = response_idx[:max_tokens]

    # Step 1: prefill the prompt once and build KV cache
    prompt_ids = input_ids[:, :prompt_len]
    with torch.no_grad():
        prefill = model(input_ids=prompt_ids, use_cache=True)
        past_key_values = prefill.past_key_values

    # Step 2: per-token attribution loop
    rows_out: List[Dict[str, Any]] = []
    for i in range(len(response_idx_to_analyze)):
        current_pos = response_idx_to_analyze[i]
        if (current_pos + 1) >= input_ids.shape[1]:
            break
        current_input_ids = input_ids[:, current_pos : current_pos + 1]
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
                prompt_len=prompt_len,
            )

        past_key_values = attribution_result["past_key_values"]
        contribs = attribution_result["contributions"]

        token_str = tokenizer.decode(target_token_id).replace("\n", "\\n").replace("\r", "\\r")
        rows_out.append(
            {
                "source_id": source_id,
                "split": split,
                "hallucination_label": hallucination_label,
                "token_index": i,
                "token_str": token_str,
                "chosen_token_prob": round(attribution_result["final_prob_direct"], 6),
                "initial_prob": round(contribs.get("initial_prob", 0.0), 6),
                "ln_contrib": round(contribs.get("ln_contrib", 0.0), 6),
                "ffn_contrib": round(contribs.get("ffn_contrib", 0.0), 6),
                "query_contrib": round(contribs.get("query_contrib", 0.0), 6),
                "rag_contrib": round(contribs.get("rag_contrib", 0.0), 6),
                "past_contrib": round(contribs.get("past_contrib", 0.0), 6),
                "self_contrib": round(contribs.get("self_contrib", 0.0), 6),
            }
        )

    return rows_out


def smoke_test(model, tokenizer, source_map, rows, n_samples: int) -> int:
    """Run a small smoke test: n_samples × a few tokens; verify Theorem 1 sanity
    (sum of 7 contributions ≈ final_prob_direct to 1e-4)."""
    logger.info("=== SMOKE TEST (n_samples=%d) ===", n_samples)
    ok = 0
    for i in range(min(n_samples, len(rows))):
        row = rows[i]
        sid = row["source_id"]
        if sid not in source_map:
            continue
        src = source_map[sid]
        out = process_one_sample(model, tokenizer, row, src, max_tokens_per_sample=5)
        if not out:
            logger.warning("Smoke sample %d: no tokens processed", i)
            continue
        for r in out[:3]:
            tot = (
                r["initial_prob"]
                + r["ln_contrib"]
                + r["ffn_contrib"]
                + r["query_contrib"]
                + r["rag_contrib"]
                + r["past_contrib"]
                + r["self_contrib"]
            )
            err = abs(tot - r["chosen_token_prob"])
            status = "OK" if err < 1e-4 else "FAIL"
            logger.info(
                "  sid=%s tok_idx=%d chosen_p=%.6f sum=%.6f err=%.2e [%s]",
                r["source_id"],
                r["token_index"],
                r["chosen_token_prob"],
                tot,
                err,
                status,
            )
            if err < 1e-4:
                ok += 1
    logger.info("SMOKE TEST: %d/%d rows passed (err<1e-4)", ok, n_samples * 3)
    return 0 if ok == n_samples * 3 else 1


def full_run(
    model,
    tokenizer,
    source_map,
    rows,
    output_csv: Path,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
):
    # Each shard writes its OWN output file to avoid CSV append race conditions
    # across concurrent workers.  After all shards finish we concat them.
    if end_idx is None:
        end_idx = len(rows)
    rows_slice = rows[start_idx:end_idx]
    logger.info(
        "=== FULL RUN: %d samples (idx %d..%d) → %s ===",
        len(rows_slice),
        start_idx,
        end_idx,
        output_csv,
    )

    processed_ids = set()
    file_exists = output_csv.exists()
    if file_exists:
        import pandas as pd
        try:
            df_existing = pd.read_csv(output_csv, usecols=["source_id"], dtype={"source_id": str})
            processed_ids = set(df_existing["source_id"].unique())
            logger.info("Found %d already-processed source_ids in %s", len(processed_ids), output_csv)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to read existing CSV: %s — restarting", e)

    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if not file_exists:
            writer.writeheader()

        t0 = time.time()
        n_done = 0
        for i, row in enumerate(rows_slice):
            sid = str(row["source_id"])
            if sid in processed_ids:
                continue
            if sid not in source_map:
                logger.warning("Missing source_info for %s, skipping", sid)
                continue
            src = source_map[sid]
            try:
                out = process_one_sample(model, tokenizer, row, src)
                for r in out:
                    writer.writerow(r)
                f.flush()
            except Exception as e:  # noqa: BLE001
                logger.error("Sample %s failed: %s", sid, e, exc_info=True)
                continue

            n_done += 1
            if n_done % 5 == 0:
                elapsed = time.time() - t0
                logger.info(
                    "[shard %d..%d] %d/%d done elapsed=%.0fs avg=%.1fs/sample",
                    start_idx,
                    end_idx,
                    n_done,
                    len(rows_slice),
                    elapsed,
                    elapsed / max(1, n_done),
                )

    logger.info("Shard %d..%d complete: %s", start_idx, end_idx, output_csv)


# ============================================================================
# Main
# ============================================================================
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="Run a smoke test with N samples (skips full run)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Default depends on --split.",
    )
    parser.add_argument("--start", type=int, default=0, help="Start sample index (inclusive)")
    parser.add_argument("--end", type=int, default=0, help="End sample index (exclusive). 0=all remaining")
    parser.add_argument(
        "--split", default="test", choices=["test", "train"],
        help="Which split to extract (default: test). Controls input JSONL and default output path.",
    )
    args = parser.parse_args()

    if args.output is None:
        if args.split == "train":
            args.output = str(OUTPUT_DIR / "attribution_feature_qwen3-8b_train_proc_0.csv")
        else:
            args.output = str(OUTPUT_DIR / "attribution_feature_qwen3-8b_proc_0.csv")

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        logger.info("CUDA_VISIBLE_DEVICES=%d", args.gpu)

    source_map = load_source_info()
    if args.split == "train":
        train_path = THIS_FILE.parent / "qwen3_outputs" / "stage1" / "response_with_qwen3_8b_train.jsonl"
        if not train_path.exists():
            sys.exit(f"Train responses not found: {train_path}")
        rows = []
        with train_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        logger.info("Loaded %d train responses from %s", len(rows), train_path.name)
    else:
        rows = load_qwen_or_reference_rows()
    model, tokenizer = load_model_and_tokenizer(args.dtype)

    if args.smoke > 0:
        return smoke_test(model, tokenizer, source_map, rows, args.smoke)

    end_idx = args.end if args.end > 0 else len(rows)
    full_run(
        model,
        tokenizer,
        source_map,
        rows,
        Path(args.output),
        start_idx=args.start,
        end_idx=end_idx,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
