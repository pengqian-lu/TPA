#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 - Qwen3-8B response generation for RAGTruth
====================================================

Generate Qwen3-8B responses on the same 450 test source_ids that LLaMA-3-8B is
evaluated on, so the output JSONL schema lines up with
`response_with_llama3_8b.jsonl` and downstream pipeline stages can reuse it
unchanged.

Key settings:
  - Model: Qwen/Qwen3-8B (dense, 36 layers, GQA 32q/8kv, no sliding window)
  - Temperature: 0.0 (greedy decode, matches the LLaMA-3-8B RAGTruth subset)
  - System prompt: none (Qwen3 has no default system message)
  - Chat template: apply_chat_template(messages, tokenize=False,
      add_generation_prompt=True, enable_thinking=False)
  - Thinking mode: disabled (single-turn RAG, no CoT)
  - Dtype: float32 (matches paper methodology)
  - attn_implementation: "eager"
  - Max new tokens: 600

Output schema (match response_with_llama3_8b.jsonl):
  id, source_id, model, temperature, labels, split, quality, response

Resumable: on startup the output file's source_ids are scanned and skipped.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# =============================================================================
# Paths
# =============================================================================
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
DATA_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = THIS_FILE.parent / "qwen3_outputs" / "stage1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_INFO_PATH = DATA_DIR / "source_info.jsonl"
REFERENCE_RESPONSES_PATH = DATA_DIR / "response_with_llama3_8b.jsonl"
OUTPUT_PATH = OUTPUT_DIR / "response_with_qwen3_8b.jsonl"

HF_MODEL_ID = "Qwen/Qwen3-8B"
REFERENCE_MODEL = "llama-3-8b-instruct"  # used to derive the 450 test source_ids
OUTPUT_MODEL_NAME = "qwen3-8b"  # model field written to JSONL

DEFAULT_MAX_NEW_TOKENS = 600
DEFAULT_DTYPE = "float32"  # fp32 to match paper methodology


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("stage1_generate")


# =============================================================================
# Data loading
# =============================================================================
def load_source_info() -> Dict[str, Dict[str, Any]]:
    """source_id -> {source_id, task_type, source, source_info, prompt}"""
    logger.info("Loading source_info from %s", SOURCE_INFO_PATH)
    mapping: Dict[str, Dict[str, Any]] = {}
    with SOURCE_INFO_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            mapping[row["source_id"]] = row
    logger.info("Loaded %d source_info rows", len(mapping))
    return mapping


def load_reference_target_ids() -> List[Dict[str, Any]]:
    """
    Extract the 450 LLaMA-3-8B-Instruct test samples from
    `response_with_llama3_8b.jsonl`. Qwen3-8B generates responses on the same
    source_id set so the results line up with the paper's LLaMA-3-8B numbers.
    Returns rows with the source_id / split / id / labels schema.
    """
    logger.info("Loading reference subset from %s", REFERENCE_RESPONSES_PATH)
    rows: List[Dict[str, Any]] = []
    with REFERENCE_RESPONSES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("model") == REFERENCE_MODEL:
                rows.append(row)
    logger.info(
        "Loaded %d reference %s rows (expected 450 test)", len(rows), REFERENCE_MODEL
    )
    return rows


def load_existing_output(path: Path) -> Dict[str, Dict[str, Any]]:
    """Resume support: returns already-written source_id -> row."""
    existing: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                existing[row["source_id"]] = row
            except Exception:  # noqa: BLE001
                logger.warning("Skipping malformed line in %s", path)
    logger.info("Found %d already-processed rows in %s", len(existing), path)
    return existing


# =============================================================================
# Generation
# =============================================================================
def load_model_and_tokenizer(dtype: str):
    """Load Qwen3-8B with the exact settings we want."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[dtype]

    logger.info("Loading tokenizer %s", HF_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading model %s (dtype=%s)", HF_MODEL_ID, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    logger.info("Model on %s", model.device)
    return model, tokenizer


def build_prompt_text(tokenizer, user_prompt: str) -> str:
    """
    Build the exact text we feed Qwen3.
    - Single user message (no system — Qwen3 has no default system)
    - add_generation_prompt=True
    - enable_thinking=False (Qwen3's thinking mode OFF)
    """
    messages = [{"role": "user", "content": user_prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # turn off Qwen3 thinking mode
        )
    except TypeError:
        # Older tokenizer versions without enable_thinking kwarg
        logger.warning("apply_chat_template without enable_thinking kwarg; using default.")
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def generate_one(model, tokenizer, prompt_text: str, max_new_tokens: int) -> str:
    """
    Greedy decode (temperature=0 equivalent: do_sample=False).
    Returns the newly-generated text (prompt stripped off).
    """
    import torch

    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    prompt_len = inputs.input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # Strip off the prompt tokens, decode only the response
    new_token_ids = out[0, prompt_len:]
    response = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    return response.strip()


# =============================================================================
# Main
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Qwen3-8B responses for RAGTruth test subset.")
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--dtype",
        type=str,
        default=DEFAULT_DTYPE,
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap the number of samples processed (0 = all). Useful for smoke tests.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="Set CUDA_VISIBLE_DEVICES to this value before loading torch (optional).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "train"],
        help="Which RAGTruth split to generate. 'test' = 450 (original), 'train' = 2515.",
    )
    args = parser.parse_args()

    if args.gpu is not None:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        logger.info("CUDA_VISIBLE_DEVICES set to %d", args.gpu)

    # Load data
    source_map = load_source_info()
    if args.split == "train":
        output_path = OUTPUT_DIR / "response_with_qwen3_8b_train.jsonl"
        # For train split, use ALL 2515 train source_ids (not model-specific)
        all_resps = [json.loads(l) for l in REFERENCE_RESPONSES_PATH.open()]
        seen = set()
        reference_rows = []
        for r in all_resps:
            sid = str(r["source_id"])
            if r.get("split") == "train" and sid not in seen:
                seen.add(sid)
                reference_rows.append({"source_id": sid, "split": "train", "id": f"qwen3-8b-{sid}"})
        logger.info("Train split: %d unique source_ids", len(reference_rows))
    else:
        output_path = OUTPUT_PATH
        reference_rows = load_reference_target_ids()
    existing = load_existing_output(output_path)

    # Build the work list (source_id + split + ref id + empty labels to be filled later)
    todo: List[Dict[str, Any]] = []
    for ref in reference_rows:
        sid = ref["source_id"]
        if sid in existing:
            continue
        if sid not in source_map:
            logger.warning("source_id %s not in source_info, skipping", sid)
            continue
        src = source_map[sid]
        todo.append(
            {
                "source_id": sid,
                "split": ref["split"],
                "ref_id": ref.get("id"),
                "prompt": src["prompt"],
                "task_type": src["task_type"],
                "source": src["source"],
            }
        )

    if args.limit > 0:
        todo = todo[: args.limit]

    logger.info("%d samples to generate (%d already in output)", len(todo), len(existing))
    if not todo:
        logger.info("Nothing to do. Exiting.")
        return 0

    # Load model
    model, tokenizer = load_model_and_tokenizer(args.dtype)

    # Sanity check the first prompt format
    first = todo[0]
    first_prompt_text = build_prompt_text(tokenizer, first["prompt"])
    logger.info(
        "First prompt sanity:\n  head (100c): %r\n  tail (60c): %r\n  total chars: %d",
        first_prompt_text[:100],
        first_prompt_text[-60:],
        len(first_prompt_text),
    )

    # Generate loop (append one-by-one for crash safety)
    t0 = time.time()
    with output_path.open("a", encoding="utf-8") as f_out:
        for i, item in enumerate(todo):
            t_start = time.time()
            prompt_text = build_prompt_text(tokenizer, item["prompt"])
            response = generate_one(model, tokenizer, prompt_text, args.max_new_tokens)
            out_row = {
                "id": f"{OUTPUT_MODEL_NAME}-{item['source_id']}",
                "source_id": item["source_id"],
                "model": OUTPUT_MODEL_NAME,
                "temperature": 0.0,
                "labels": [],  # to be filled by Stage 3 (R1 judge)
                "split": item["split"],
                "quality": "good",
                "response": response,
            }
            f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            f_out.flush()
            dt = time.time() - t_start
            elapsed = time.time() - t0
            eta = (len(todo) - i - 1) * (elapsed / (i + 1))
            if (i + 1) % 10 == 0 or i == 0:
                logger.info(
                    "[%d/%d] sid=%s task=%s tokens=%d time=%.1fs elapsed=%.0fs eta=%.0fs",
                    i + 1,
                    len(todo),
                    item["source_id"],
                    item["task_type"],
                    len(response.split()),
                    dt,
                    elapsed,
                    eta,
                )

    logger.info("Done. Output: %s", OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
