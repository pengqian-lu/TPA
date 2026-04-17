#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TPA detection on Qwen3-8B RAGTruth features.

Train on the RAGTruth train split (2515 samples) and evaluate on the held-out
test split (450 samples). Mirrors the Protocol I setup used for LLaMA-2 in
3_detect_ragtruth.py.

Usage:
  python qwen3_6_detect_tpa.py
  python qwen3_6_detect_tpa.py --n_optuna 200
"""

import argparse
import glob
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from scipy.stats import mode
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from tqdm.auto import tqdm
from xgboost.callback import EarlyStopping

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

THIS = Path(__file__).resolve()
ROOT = THIS.parent
INPUT_DIR = ROOT / "qwen3_outputs" / "stage5"
RESULT_DIR = ROOT / "qwen3_outputs" / "results"
RESULT_DIR.mkdir(exist_ok=True)
SUMMARY_CSV_PATH = RESULT_DIR / "qwen3_8b_ragtruth_results.csv"

RANDOM_STATE = 42
ENSEMBLE_SIZE = 5
N_FOLDS = 20
N_OPTUNA_TRIALS = 50

MASTER_POS_TAG_LIST = [
    "AUX", "DET", "NOUN", "ADP", "SPACE", "NUM", "CCONJ", "ADV", "PUNCT",
    "VERB", "PROPN", "X", "INTJ", "PRON", "ADJ", "SCONJ", "PART", "SYM",
]
ATTRIBUTION_FEATURES = [
    "initial_prob", "ln_contrib", "ffn_contrib",
    "query_contrib", "rag_contrib", "past_contrib", "self_contrib",
]
MODEL_NAME = "qwen3-8b"
MODEL_KEY = "qwen3_8b"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_and_process_data() -> pd.DataFrame:
    print("[Data] Loading Qwen3-8B attribution + POS ...")

    test_pattern = str(INPUT_DIR / f"attribution_feature_{MODEL_NAME}_proc_*.csv")
    train_pattern = str(INPUT_DIR / f"attribution_feature_{MODEL_NAME}_train_proc_*.csv")
    test_files = sorted(glob.glob(test_pattern))
    train_files = sorted(glob.glob(train_pattern))
    if not test_files:
        sys.exit(f"No attribution files matching {test_pattern}")
    if not train_files:
        sys.exit(f"No train attribution files matching {train_pattern}")
    df_list = [pd.read_csv(f, dtype={"source_id": str}) for f in test_files + train_files]
    print(f"[Data] Loaded {len(test_files)} test + {len(train_files)} train CSV files")
    attribution_df = pd.concat(df_list, ignore_index=True)

    pos_paths = [
        INPUT_DIR / f"pos_tags_{MODEL_NAME}.csv",
        INPUT_DIR / f"pos_tags_{MODEL_NAME}_train.csv",
    ]
    pos_dfs = []
    for p in pos_paths:
        if not p.exists():
            sys.exit(f"POS file missing: {p}")
        pos_dfs.append(pd.read_csv(p, dtype={"source_id": str}))
    pos_df = pd.concat(pos_dfs, ignore_index=True)

    merged = pd.merge(
        attribution_df,
        pos_df[["source_id", "token_index", "pos_tag"]],
        on=["source_id", "token_index"],
        how="left",
    )
    merged = merged.drop_duplicates(subset=["source_id", "token_index"], keep="first")

    filtered = merged[merged["pos_tag"].isin(MASTER_POS_TAG_LIST)].copy()
    grouped = filtered.groupby(["source_id", "pos_tag"])[ATTRIBUTION_FEATURES].mean()
    unstacked = grouped.unstack(level="pos_tag")
    if not unstacked.empty:
        unstacked.columns = [f"{feat}_{pos.lower()}" for feat, pos in unstacked.columns]

    all_feat_cols = [
        f"{attr}_{pos.lower()}"
        for pos in MASTER_POS_TAG_LIST
        for attr in ATTRIBUTION_FEATURES
    ]
    unstacked = unstacked.reindex(columns=all_feat_cols, fill_value=0.0)

    base = (
        merged[["source_id", "split", "hallucination_label"]]
        .drop_duplicates(subset="source_id")
        .set_index("source_id")
    )
    question_df = pd.merge(base, unstacked, on="source_id", how="left")
    question_df[all_feat_cols] = question_df[all_feat_cols].fillna(0.0)
    question_df = question_df.reset_index()

    print(f"[Data] question_df shape: {question_df.shape}")
    print(f"[Data] label dist: {question_df['hallucination_label'].value_counts().to_dict()}")
    return question_df


def run_optuna_search(X, y, model_key: str, n_trials: int = N_OPTUNA_TRIALS):
    db_path = RESULT_DIR / f"qwen3_{model_key}_ragtruth_opt.db"
    storage_url = f"sqlite:///{db_path}"
    study_name = f"ragtruth_qwen3_{model_key}_opt"

    print(f"[Optuna] Storage: {storage_url}")

    pos_weight_full = (y == 0).sum() / max((y == 1).sum(), 1)

    def objective(trial):
        param = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_estimators": 1000,
            "n_jobs": 1,
            "random_state": RANDOM_STATE,
            # Class weighting for imbalanced Qwen3 label distribution (24% positives)
            "scale_pos_weight": pos_weight_full,
            "learning_rate": trial.suggest_categorical("learning_rate", [0.01, 0.02, 0.05, 0.1]),
            "max_depth": trial.suggest_categorical("max_depth", [4, 5, 6, 7]),
            "subsample": trial.suggest_categorical("subsample", [0.6, 0.7, 0.8]),
            "colsample_bytree": trial.suggest_categorical("colsample_bytree", [0.7, 0.8, 0.9]),
            "gamma": trial.suggest_categorical("gamma", [0.1, 0.2, 0.5]),
            "reg_alpha": trial.suggest_categorical("reg_alpha", [0.01, 0.1, 0.5]),
            "reg_lambda": trial.suggest_categorical("reg_lambda", [1, 1.5, 2]),
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        model = xgb.XGBClassifier(**param)
        scores = cross_val_score(model, X, y, cv=cv, scoring="f1", n_jobs=1)
        return scores.mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"[Optuna] Existing completed: {completed}/{n_trials}")
    if completed < n_trials:
        study.optimize(
            objective,
            n_trials=n_trials - completed,
            n_jobs=1,
            show_progress_bar=True,
        )
    print(f"[Optuna] Best params: {study.best_params}")
    return study.best_params


def save_result_row(model_name: str, seed: int, metrics: dict) -> None:
    exists = SUMMARY_CSV_PATH.exists()
    with SUMMARY_CSV_PATH.open("a") as f:
        if not exists:
            f.write("Model,Seed,F1,AUC,Precision,Recall\n")
        f.write(
            f"{model_name},{seed},{metrics['f1']:.4f},{metrics['auc']:.4f},"
            f"{metrics['precision']:.4f},{metrics['recall']:.4f}\n"
        )


def train_standard_strategy(question_df: pd.DataFrame, n_optuna: int = N_OPTUNA_TRIALS) -> pd.DataFrame:
    """Train on train split, evaluate on held-out test split (matches paper 3_detect_ragtruth.py)."""
    print(f"[Train] Train/Test split for {MODEL_NAME}")

    train_df = question_df[question_df["split"] == "train"].copy()
    test_df = question_df[question_df["split"] == "test"].copy()
    if train_df.empty or test_df.empty:
        sys.exit(f"Need both train and test splits. Got train={len(train_df)}, test={len(test_df)}")

    feat_cols = [c for c in train_df.columns if c not in ("source_id", "split", "hallucination_label")]
    X_train = train_df[feat_cols].values
    y_train = train_df["hallucination_label"].astype(int).values
    X_test = test_df[feat_cols].values
    y_test = test_df["hallucination_label"].astype(int).values

    print(f"[Train] train={len(train_df)} (pos={y_train.sum()}, {100*y_train.mean():.1f}%)")
    print(f"[Train] test={len(test_df)} (pos={y_test.sum()}, {100*y_test.mean():.1f}%)")

    best_params = run_optuna_search(X_train, y_train, f"{MODEL_KEY}", n_trials=n_optuna)

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    results = []
    for outer_seed in tqdm([1, 2, 3, 4, 5], desc="Outer Seeds"):
        set_seed(outer_seed)
        member_preds = []
        member_probs = []

        for i in range(ENSEMBLE_SIZE):
            member_seed = outer_seed * 1000 + i
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=member_seed, stratify=y_train,
            )
            params = {k: v for k, v in best_params.items() if k != "scale_pos_weight"}
            params["scale_pos_weight"] = pos_weight
            model = xgb.XGBClassifier(
                **params,
                n_estimators=1000,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=member_seed,
                n_jobs=1,
                callbacks=[EarlyStopping(rounds=50, save_best=True)],
            )
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            member_preds.append(model.predict(X_test))
            member_probs.append(model.predict_proba(X_test)[:, 1])

        stacked_preds = np.array(member_preds)
        stacked_probs = np.array(member_probs)
        hard_votes, _ = mode(stacked_preds, axis=0)
        final_preds = hard_votes.ravel() if hard_votes.ndim > 1 else hard_votes
        final_probs = np.mean(stacked_probs, axis=0)

        metrics = {
            "f1": f1_score(y_test, final_preds),
            "auc": roc_auc_score(y_test, final_probs),
            "precision": precision_score(y_test, final_preds, zero_division=0),
            "recall": recall_score(y_test, final_preds, zero_division=0),
        }
        results.append(metrics)
        save_result_row(f"{MODEL_NAME}", outer_seed, metrics)
        print(
            f"  seed={outer_seed} F1={metrics['f1']:.4f} AUC={metrics['auc']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
        )

    return pd.DataFrame(results)


def main() -> int:
    parser = argparse.ArgumentParser(description="TPA detection on Qwen3-8B")
    parser.add_argument(
        "--n_optuna", type=int, default=N_OPTUNA_TRIALS,
        help=f"Number of Optuna trials (default: {N_OPTUNA_TRIALS})",
    )
    args = parser.parse_args()

    question_df = load_and_process_data()

    res_df = train_standard_strategy(question_df, n_optuna=args.n_optuna)

    print("\n" + "=" * 50)
    print(f"Final Ensemble Results for {MODEL_NAME} (Mean ± Std over 5 seeds)")
    print("=" * 50)
    stats = res_df.agg(["mean", "std"])
    for col in ["f1", "auc", "precision", "recall"]:
        m = stats.loc["mean", col]
        s = stats.loc["std", col]
        print(f"  {col.upper():>10}: {m:.4f} ± {s:.4f}")
    print(f"\nPer-seed CSV: {SUMMARY_CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
