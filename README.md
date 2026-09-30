# TPA: Next Token Probability Attribution

Official code for the paper **"TPA: Next Token Probability Attribution for
Detecting Hallucinations in RAG"** by Pengqian Lu, Jie Lu, Anjin Liu and
Guangquan Zhang, **accepted at ACL 2026 (Main Conference)**.

The repository ships the TPA feature-extraction and detection pipelines for
LLaMA-2-7B/13B, LLaMA-3-8B, Mistral-7B-Instruct, and (added for the
camera-ready) Qwen3-8B, together with a patched `transformers-4.56.1` fork
that contains the TPA modifications to the LLaMA / Mistral / Qwen3 modeling
files. Datasets are not redistributed; see `dataset/README.md`.

All commands below assume you are in the `code/` directory:

```bash
cd code
```

Use `code/environment.yml` to build the conda environment.

## Reproduce Experiment Results

### Step 1: get the component attributions

For RAGTruth with Llama2-7B / Llama2-13B / Mistral-7B-Instruct:

```bash
python 1_get_attritbution_ragtruth_llama2.py --model_name llama-2-7b-chat
```

`model_name` options: `llama-2-7b-chat`, `llama-2-13b-chat`, `mistral-7B-instruct`.

For RAGTruth with Llama3-8B:

```bash
python 1_get_attritbution_ragtruth_llama3.py
```

For Dolly (AC) with Llama2-7B / Llama2-13B:

```bash
python 1_get_attritbution_dolly_llama2.py --model_name llama-2-7b-chat
```

`model_name` options: `llama-2-7b-chat`, `llama-2-13b-chat`.

For Dolly (AC) with Llama3-8B:

```bash
python 1_get_attritbution_dolly_llama3.py
```

### Step 2: POS tag for each token

```bash
python 2_get_pos_tag_fine_grained.py --model_name llama-2-7b-chat --dataset ragtruth
```

`model_name` options: `llama-2-7b-chat`, `llama-2-13b-chat`, `mistral-7B-instruct`, `llama-3-8b-instruct`.

`dataset` options: `ragtruth`, `dolly`. (`mistral-7B-instruct` is only available for RAGTruth.)

### Step 3: hallucination detection

For RAGTruth:

```bash
python 3_detect_ragtruth.py --model_name llama-2-7b-chat
```

`model_name` options: `llama-2-7b-chat`, `llama-2-13b-chat`, `mistral-7B-instruct`, `llama-3-8b-instruct`.

For Llama3-8B, the detector uses strict nested evaluation on the released
447-example subset. Each of five outer seeds has 20 stratified folds. Every
outer fold runs its own 50-trial Optuna search with 5-fold cross-validation
using only outer-train rows. The outer-test rows are used only once for that
fold's prediction. The five ensemble probabilities are averaged, and a 0.5
threshold produces the binary predictions used for Recall and F1.

Each Optuna study is persisted separately under `code/results/`. The matching
trial table and selected hyperparameters are written to
`code/results/optuna_artifacts/`, so a completed search can be audited or
resumed without exposing outer-test labels to tuning.

For Dolly (AC):

```bash
python 3_detect_dolly.py --model_name llama-2-7b-chat
```

`model_name` options: `llama-2-7b-chat`, `llama-2-13b-chat`, `llama-3-8b-instruct`.

## Qwen3-8B Extension

The ACL 2026 camera-ready adds a Qwen3-8B pipeline that reuses the same
`transformers-4.56.1/` fork as the original scripts. The TPA patches live in
both `models/llama/modeling_llama.py` (original) and
`models/qwen3/modeling_qwen3.py` (added for the camera-ready). The Qwen3
stages insert `../transformers-4.56.1/src/` at the front of `PYTHONPATH` so
the local fork shadows any system-installed `transformers` package.

### Scripts

| # | Script | Purpose |
|---|--------|---------|
| 1 | `qwen3_1_generate_responses.py` | Generate Qwen3-8B RAGTruth responses (greedy, fp32). `--split {test,train}` |
| 2 | `qwen3_2_opus_judge_cli.sh` | Label responses for hallucination via Claude Opus (per-sample CLI invocation). |
| 3 | `qwen3_3_extract_attribution.py` | Extract per-token TPA attribution (7-source decomposition). `--split --gpu --start --end` |
| 4 | `qwen3_4_postprocess_labels.py` | Sync `hallucination_label` from the JSONL into the attribution CSVs. |
| 5 | `qwen3_5_pos_tags.py` | POS tagging with spaCy. `--split` |
| 6 | `qwen3_6_detect_tpa.py` | Train/test split detection with XGBoost ensemble. `--n_optuna` |

### Quick evaluation from cached features

All stage-1 through stage-5 artefacts are shipped under `qwen3_outputs/`, so
you can reproduce the Qwen3-8B detection numbers in a single command:

```bash
python qwen3_6_detect_tpa.py --n_optuna 100
```

This reads `qwen3_outputs/stage5/` and writes per-seed results to
`qwen3_outputs/results/qwen3_8b_ragtruth_results.csv`. The Optuna study is
persisted to an SQLite DB alongside the CSV, so repeated runs resume from the
cached trials instead of starting over.

### Full pipeline (from scratch)

Run each stage in order. All outputs land under `code/qwen3_outputs/`.

```bash
# Stage 1: generate Qwen3-8B responses (greedy, fp32, ~5 h per split on 1x A100)
python qwen3_1_generate_responses.py --split test
python qwen3_1_generate_responses.py --split train

# Stage 2: hallucination labels via Claude Opus (CLI, ~2 h for 2965 samples).
#   Requires the `claude` CLI on PATH and an active Anthropic account.
#   The script takes a per-sample JSON and appends 0/1 labels.
bash qwen3_2_opus_judge_cli.sh <sample.json> qwen3_outputs/stage2/labels.csv

# Stage 3: per-token TPA attribution (requires the patched transformers fork).
#   Shard across GPUs with --gpu / --start / --end for faster runs.
python qwen3_3_extract_attribution.py --split test  --gpu 0
python qwen3_3_extract_attribution.py --split train --gpu 0 --start 0    --end 838
python qwen3_3_extract_attribution.py --split train --gpu 1 --start 838  --end 1676
python qwen3_3_extract_attribution.py --split train --gpu 2 --start 1676 --end 2515

# Stage 4: sync hallucination_label from Stage 1 JSONL into the Stage 3 CSVs.
python qwen3_4_postprocess_labels.py

# Stage 5: spaCy POS tagging (requires en_core_web_sm).
python qwen3_5_pos_tags.py --split test
python qwen3_5_pos_tags.py --split train

# Stage 6: XGBoost detection with 100 Optuna trials.
python qwen3_6_detect_tpa.py --n_optuna 100
```

### Output layout

All Qwen3 cached artefacts live under `qwen3_outputs/`:

```
code/qwen3_outputs/
├── stage1/     Qwen3 responses + hallucination labels (stage 1)
├── stage5/     Qwen3 attribution CSVs + POS tags (stage 5)
├── results/    Qwen3 Optuna DB and result summary CSV (stage 6)
└── opus_cli/   raw Opus CLI judge outputs + LLaMA-2 validation labels (stage 2)
```

## Citation

ACL 2026 proceedings: 

@inproceedings{lu-etal-2026-tpa,
    title = "{TPA}: Next Token Probability Attribution for Detecting Hallucinations in {RAG}",
    author = "Lu, Pengqian  and
      Lu, Jie  and
      Liu, Anjin  and
      Zhang, Guangquan",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1159/",
    doi = "10.18653/v1/2026.acl-long.1159",
    pages = "25273--25292",
    ISBN = "979-8-89176-390-6"
}

arXiv preprint:

```bibtex
@article{lu2025tpa,
  title={TPA: Next Token Probability Attribution for Detecting Hallucinations in RAG},
  author={Lu, Pengqian and Lu, Jie and Liu, Anjin and Zhang, Guangquan},
  journal={arXiv preprint arXiv:2512.07515},
  year={2025}
}
```

## License

Released under the MIT License. See `LICENSE`.
