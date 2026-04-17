import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from tqdm.auto import tqdm
import warnings
import glob
import os
import optuna
import random
import argparse
from scipy.stats import mode
import sys

# =============================================================================
#   Global config
# =============================================================================
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

os.makedirs("./results", exist_ok=True)
os.makedirs("./figs", exist_ok=True)

# Fixed parameters
BASE_DIR = "./attribution_results_dolly"
SUMMARY_CSV_PATH = './dolly_results.csv'
ENSEMBLE_SIZE = 5  # number of base learners per ensemble
RANDOM_STATE = 42

# Feature lists
ATTRIBUTION_FEATURES = [
    'initial_prob', 'ln_contrib', 'ffn_contrib',
    'query_contrib', 'rag_contrib', 'past_contrib', 'self_contrib'
]

MASTER_POS_TAG_LIST = [
    'AUX', 'DET', 'NOUN', 'ADP', 'SPACE', 'NUM', 'CCONJ', 'ADV', 'PUNCT',
    'VERB', 'PROPN', 'X', 'INTJ', 'PRON', 'ADJ', 'SCONJ', 'PART', 'SYM'
]

# =============================================================================
#   1. Data processing (supports ablation)
# =============================================================================
def load_data_for_model(model_name, feature_mode):
    """
    Load attribution features and build sample-level features according to
    feature_mode. feature_mode in {'pos', 'mean', 'mean_std'}.
    """
    print(f"\n[Data Load] Model: {model_name} | Mode: {feature_mode} ...")

    # 1. Read the attribution CSVs.
    attribution_file_pattern = os.path.join(BASE_DIR, f"attribution_feature_{model_name}_proc_*.csv")
    attribution_files = sorted(glob.glob(attribution_file_pattern))

    if not attribution_files:
        raise FileNotFoundError(f"No attribution files found for {model_name}: {attribution_file_pattern}")

    attribution_df_list = [pd.read_csv(f, dtype={'source_id': str}) for f in attribution_files]
    attribution_df = pd.concat(attribution_df_list, ignore_index=True)

    # Base info (label + split) per source_id.
    base_info = attribution_df[['source_id', 'split', 'hallucination_label']].drop_duplicates(subset='source_id').set_index('source_id')

    final_features = pd.DataFrame()

    # -------------------------------------------
    # MODE A: POS-aware aggregation (paper default)
    # -------------------------------------------
    if feature_mode == 'pos':
        pos_tag_file = os.path.join(BASE_DIR, f"pos_tags_{model_name}.csv")
        if not os.path.exists(pos_tag_file):
            raise FileNotFoundError(f"POS tag file not found: {pos_tag_file}")

        pos_df = pd.read_csv(pos_tag_file, dtype={'source_id': str})
        merged_df = pd.merge(attribution_df, pos_df[['source_id', 'token_index', 'pos_tag']],
                             on=['source_id', 'token_index'], how='left')

        # Aggregate by (source_id, pos_tag).
        filtered_df = merged_df[merged_df['pos_tag'].isin(MASTER_POS_TAG_LIST)].copy()
        grouped = filtered_df.groupby(['source_id', 'pos_tag'])[ATTRIBUTION_FEATURES].mean()
        unstacked = grouped.unstack(level='pos_tag')

        if not unstacked.empty:
            unstacked.columns = [f'{feature}_{pos.lower()}' for feature, pos in unstacked.columns]

        # Fill in any POS tag that never appeared.
        all_feature_columns = [f'{attr}_{pos.lower()}' for pos in MASTER_POS_TAG_LIST for attr in ATTRIBUTION_FEATURES]
        final_features = unstacked.reindex(columns=all_feature_columns, fill_value=0.0)

    # -------------------------------------------
    # MODE B: Global mean (7 features)
    # -------------------------------------------
    elif feature_mode == 'mean':
        print("   Aggregation: global mean (no POS)")
        grouped = attribution_df.groupby('source_id')[ATTRIBUTION_FEATURES].mean()
        grouped.columns = [f'{col}_mean' for col in grouped.columns]
        final_features = grouped

    # -------------------------------------------
    # MODE C: Global mean + std (14 features)
    # -------------------------------------------
    elif feature_mode == 'mean_std':
        print("   Aggregation: global mean + std (no POS)")
        grouped = attribution_df.groupby('source_id')[ATTRIBUTION_FEATURES].agg(['mean', 'std'])
        # Flatten column names.
        grouped.columns = [f'{col[0]}_{col[1]}' for col in grouped.columns]
        final_features = grouped.fillna(0)  # std is NaN for samples with a single token.

    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    # Join base info with features.
    question_df = pd.merge(base_info, final_features, left_index=True, right_index=True, how='left')

    # Fill missing values.
    feat_cols = final_features.columns.tolist()
    question_df[feat_cols] = question_df[feat_cols].fillna(0.0)

    # Dolly is small; we keep the whole dataframe (LOO happens downstream).
    question_df = question_df.reset_index()

    print(f"Data ready. Shape: {question_df.shape}")
    return question_df

# =============================================================================
#   2. Optuna optimisation
# =============================================================================
def run_optuna_search(X, y, model_short_name, feature_mode, n_trials=50):
    """Run Optuna search and persist to SQLite; one DB per feature mode."""
    db_name = f"dolly_{model_short_name}_{feature_mode}_opt.db"
    storage_url = f"sqlite:///{os.path.join('./results', db_name)}"
    study_name = f"dolly_{model_short_name}_{feature_mode}_opt"

    print(f"\n🔍 [Optuna] Storage: {storage_url}")
    
    def objective(trial):
        param = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'n_estimators': 1000,
            'n_jobs': 1, 
            'random_state': RANDOM_STATE,
            'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.02, 0.05, 0.1]),
            'max_depth': trial.suggest_categorical('max_depth', [3, 4, 5, 6, 7]),
            'subsample': trial.suggest_categorical('subsample', [0.6, 0.7, 0.8]),
            'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.7, 0.8, 0.9]),
            'gamma': trial.suggest_categorical('gamma', [0.1, 0.2, 0.5]),
            'reg_alpha': trial.suggest_categorical('reg_alpha', [0.01, 0.1, 0.5]),
            'reg_lambda': trial.suggest_categorical('reg_lambda', [1, 1.5, 2]),
            # Class imbalance weighting.
            'scale_pos_weight': (len(y) - sum(y)) / sum(y) if sum(y) > 0 else 1
        }

        # 5-fold CV for hyperparameter search.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        model = xgb.XGBClassifier(**param)
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=1)
        return scores.mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    study = optuna.create_study(
        study_name=study_name, 
        storage=storage_url, 
        direction='maximize', 
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    
    completed_trials = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"   Completed trials: {completed_trials}/{n_trials}")

    if completed_trials < n_trials:
        print("   Running remaining trials...")
        study.optimize(objective, n_trials=n_trials - completed_trials, n_jobs=1, show_progress_bar=True)

    print(f"   Best params: {study.best_params}")
    return study.best_params

# =============================================================================
#   3. Evaluation (ensemble + LOO)
# =============================================================================

def evaluate_ensemble_loo(model_name, data_df, best_params, outer_seed):
    """
    Run LOO evaluation using the globally-optimised best_params (not per-fold).
    """
    feature_columns = [col for col in data_df.columns if col not in ['source_id', 'split', 'hallucination_label']]
    X_full = data_df[feature_columns].values
    y_full = data_df['hallucination_label'].values
    N_FOLDS = X_full.shape[0]

    all_preds_hard = []
    all_probs_soft = []
    all_true_labels = []
    
    loo = LeaveOneOut()

    # LOO loop.
    for fold_idx, (train_idx, test_idx) in enumerate(tqdm(loo.split(X_full), total=N_FOLDS, desc=f"LOO (Seed {outer_seed})", leave=False)):

        X_train_full, y_train_full = X_full[train_idx], y_full[train_idx]
        X_test_fold, y_test_fold = X_full[test_idx], y_full[test_idx]

        # Compute scale_pos_weight from the current fold's training set.
        count_positive = np.sum(y_train_full == 1)
        count_negative = np.sum(y_train_full == 0)
        scale_pos_weight = count_negative / count_positive if count_positive > 0 else 1

        ensemble_member_probs = []
        ensemble_member_preds = []

        # Ensemble Loop
        for member_idx in range(ENSEMBLE_SIZE):
            current_member_seed = (outer_seed * 1000) + (fold_idx * 10) + member_idx
            
            # Inner train/eval split (for early stopping).
            try:
                X_train_split, X_eval, y_train_split, y_eval = train_test_split(
                    X_train_full, y_train_full, test_size=0.2,  # small val set (Dolly is small)
                    random_state=current_member_seed,
                    stratify=y_train_full
                )
            except ValueError:
                # Fallback when stratified split fails (too few samples per class).
                X_train_split, X_eval, y_train_split, y_eval = train_test_split(
                    X_train_full, y_train_full, test_size=0.2,
                    random_state=current_member_seed
                )

            model = xgb.XGBClassifier(
                **best_params,
                n_estimators=1000,
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=current_member_seed,
                n_jobs=1,
                scale_pos_weight=scale_pos_weight,  # overrides the Optuna weight with the current fold's dynamic weight
                early_stopping_rounds=50
            )

            model.fit(X_train_split, y_train_split, eval_set=[(X_eval, y_eval)], verbose=False)
            
            # Predict on the held-out sample.
            if len(X_test_fold) > 0:
                prob = model.predict_proba(X_test_fold)[:, 1][0]
                pred = model.predict(X_test_fold)[0]
                ensemble_member_probs.append(prob)
                ensemble_member_preds.append(pred)

        # Voting
        avg_prob = np.mean(ensemble_member_probs)
        
        vote_result = mode(ensemble_member_preds, keepdims=False)
        hard_pred = vote_result.mode
        if isinstance(hard_pred, np.ndarray): 
            hard_pred = hard_pred[0]
            
        all_true_labels.append(y_test_fold[0])
        all_probs_soft.append(avg_prob)
        all_preds_hard.append(hard_pred)

    # Metrics
    result = {
        "f1": f1_score(all_true_labels, all_preds_hard),
        "auc": roc_auc_score(all_true_labels, all_probs_soft),
        "precision": precision_score(all_true_labels, all_preds_hard, zero_division=0),
        "recall": recall_score(all_true_labels, all_preds_hard, zero_division=0)
    }

    return result

# =============================================================================
#   Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="8b", help="Model version: 7b, 13b, or 8b")
    parser.add_argument("--feature_mode", type=str, default="pos",
                        choices=['pos', 'mean', 'mean_std'],
                        help="Feature mode: 'pos' (original), 'mean', or 'mean_std'")

    if 'ipykernel' in sys.modules:
        args = parser.parse_args(args=[])
    else:
        args = parser.parse_args()

    # Model configuration.
    if args.model == "7b":
        MODEL_NAME = "llama-2-7b-chat"
        MODEL_SHORT_NAME = "7b"
    elif args.model == "13b":
        MODEL_NAME = "llama-2-13b-chat"
        MODEL_SHORT_NAME = "13b"
    elif args.model == "8b":
        MODEL_NAME = "llama-3-8b-instruct"
        MODEL_SHORT_NAME = "8b"
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    feature_mode = args.feature_mode

    print("Starting Dolly evaluation (ensemble mode)...")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Mode : {feature_mode}")

    # 1. Load data.
    try:
        current_df = load_data_for_model(MODEL_NAME, feature_mode)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Extract feature matrix for Optuna search.
    feat_cols = [c for c in current_df.columns if c not in ['source_id', 'split', 'hallucination_label']]
    X_all = current_df[feat_cols].values
    y_all = current_df['hallucination_label'].values

    # 2. Global hyperparameter optimisation (5-fold CV on the full data).
    best_params = run_optuna_search(X_all, y_all, MODEL_SHORT_NAME, feature_mode)

    # 3. LOO evaluation over 5 outer seeds.
    outer_seeds = [1, 2, 3, 4, 5]

    for seed in outer_seeds:
        print(f"\nRunning outer seed: {seed}")
        set_seed = lambda s: (random.seed(s), np.random.seed(s))
        set_seed(seed)

        res = evaluate_ensemble_loo(MODEL_NAME, current_df, best_params, seed)

        print(f"  [Seed {seed}] F1: {res['f1']:.4f} | AUC: {res['auc']:.4f} | P: {res['precision']:.4f} | R: {res['recall']:.4f}")

        # Append to summary CSV (includes a FeatureMode column).
        if not os.path.exists(SUMMARY_CSV_PATH):
            with open(SUMMARY_CSV_PATH, 'w') as f:
                f.write("Model,FeatureMode,Seed,F1,AUC,Precision,Recall\n")

        with open(SUMMARY_CSV_PATH, "a") as f:
            f.write(f"{MODEL_NAME},{feature_mode},{seed},{res['f1']:.4f},{res['auc']:.4f},{res['precision']:.4f},{res['recall']:.4f}\n")

    print(f"\nAll evaluations finished. Summary saved to: {SUMMARY_CSV_PATH}")

if __name__ == "__main__":
    main()