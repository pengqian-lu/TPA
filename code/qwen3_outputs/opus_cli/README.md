# Opus CLI judge outputs

Hallucination labels for the Qwen3-8B responses, produced by invoking the
Claude Opus CLI (`claude -p --model opus --output-format json`) as a one-off
subprocess per sample via `code/qwen3_2_opus_judge_cli.sh`.

## Files

- `qwen3_labels.csv` - final labels for all 2965 Qwen3-8B samples
  (`source_id,label` with `label` in `{0, 1}`). Two passes were merged: the
  first pass labelled 2439 / 2965 samples, 526 returned `NONE` due to transient
  CLI rate limits, and a retry pass relabeled all 526 successfully. Split
  counts: test 450 samples with 108 (24.0%) hallucinations; train 2515 samples
  with 685 (27.2%) hallucinations. These labels are written into the `labels`
  field of `qwen3_outputs/stage1/response_with_qwen3_8b{,_train}.jsonl`.

- `qwen3_labels_first_pass.csv` - first-pass labels (with 526 `NONE` entries);
  kept for reference / debugging.

- `llama2_validation_450.csv` - validation run: Opus CLI labels on the 450
  LLaMA-2-7B RAGTruth test samples. Compared against the RAGTruth
  human-annotated labels, the judge achieves accuracy 0.8200, F1 0.8251, and
  Cohen's kappa 0.6399. This is the agreement evidence we use to justify the
  Opus CLI judge.

## Method

For each sample we start a fresh `claude -p --model opus --output-format json`
subprocess and feed it a conservative RAGTruth-style judging prompt. Each
subprocess has an independent context and no skill state; we parse the
`RESPONSE_HALLUCINATED: 0/1` field from the returned JSON.

## Driver script

`code/qwen3_2_opus_judge_cli.sh` (invoked once per sample).
