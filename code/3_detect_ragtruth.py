import pandas as pd
import numpy as np
import glob
import os
import argparse
import sys
import warnings
import random
import json
import optuna
import xgboost as xgb
from tqdm.auto import tqdm
from xgboost.callback import EarlyStopping
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from IPython.display import display
from scipy.stats import mode

# ==========================================
# 1. Global Configuration
# ==========================================
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

BASE_DIR = "./attribution_results"
RESULT_DIR = "./results"
SUMMARY_CSV_PATH = './ragtruth_results.csv'
os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_STATE = 42
ENSEMBLE_SIZE = 5  # 5 ensemble members per outer seed

# Model Mapping
MODEL_MAP = {
    '7b': "llama-2-7b-chat",
    '8b': "llama-3-8b-instruct",
    '13b': "llama-2-13b-chat",
    'mistral-7B-instruct': "mistral-7B-instruct"
}

# Features
MASTER_POS_TAG_LIST = [
    'AUX', 'DET', 'NOUN', 'ADP', 'SPACE', 'NUM', 'CCONJ', 'ADV', 'PUNCT',
    'VERB', 'PROPN', 'X', 'INTJ', 'PRON', 'ADJ', 'SCONJ', 'PART', 'SYM'
]
ATTRIBUTION_FEATURES = [
    'initial_prob', 'ln_contrib', 'ffn_contrib',
    'query_contrib', 'rag_contrib', 'past_contrib', 'self_contrib'
]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def aggregate_member_probabilities(member_probabilities, threshold=0.5):
    """Average ensemble probabilities and apply one fixed decision threshold."""
    final_probabilities = np.mean(np.asarray(member_probabilities), axis=0)
    final_predictions = (final_probabilities >= threshold).astype(int)
    return final_predictions, final_probabilities

# ==========================================
# 2. Data Processing
# ==========================================
def load_and_process_data(model_key, full_model_name):
    print(f"\n📥 [Data] Loading data for: {full_model_name} ...")
    
    file_pattern = os.path.join(BASE_DIR, f"attribution_feature_{full_model_name}_proc_*.csv")
    files = sorted(glob.glob(file_pattern))
    if not files:
        sys.exit(f"❌ Error: No files found for {file_pattern}")
        
    df_list = [pd.read_csv(f, dtype={'source_id': str}) for f in files]
    attribution_df = pd.concat(df_list, ignore_index=True)

    pos_file = os.path.join(BASE_DIR, f"pos_tags_{full_model_name}.csv")
    if not os.path.exists(pos_file):
        sys.exit(f"❌ Error: POS file missing {pos_file}")
    pos_df = pd.read_csv(pos_file, dtype={'source_id': str})

    merged_df = pd.merge(attribution_df, pos_df[['source_id', 'token_index', 'pos_tag']], 
                         on=['source_id', 'token_index'], how='left')
    
    # Deduplication
    merged_df = merged_df.drop_duplicates(subset=['source_id', 'token_index'], keep='first')

    # Aggregation
    filtered_df = merged_df[merged_df['pos_tag'].isin(MASTER_POS_TAG_LIST)].copy()
    grouped = filtered_df.groupby(['source_id', 'pos_tag'])[ATTRIBUTION_FEATURES].mean()
    unstacked = grouped.unstack(level='pos_tag')
    
    if not unstacked.empty:
        unstacked.columns = [f'{feature}_{pos.lower()}' for feature, pos in unstacked.columns]
    
    all_feature_columns = [f'{attr}_{pos.lower()}' for pos in MASTER_POS_TAG_LIST for attr in ATTRIBUTION_FEATURES]
    unstacked = unstacked.reindex(columns=all_feature_columns, fill_value=0.0)
    
    base_info = merged_df[['source_id', 'split', 'hallucination_label']].drop_duplicates(subset='source_id').set_index('source_id')
    question_df = pd.merge(base_info, unstacked, on='source_id', how='left')
    question_df[all_feature_columns] = question_df[all_feature_columns].fillna(0.0)
    question_df = question_df.reset_index()
    
    print(f"✅ Data prepared. Shape: {question_df.shape}")
    return question_df

# ==========================================
# 3. Optuna Optimization (Persistent)
# ==========================================
def run_optuna_search(X, y, study_key, n_trials=50):
    """
    Run an Optuna search and persist the database, trials and best parameters.

    For Llama3-8B, ``study_key`` identifies one outer seed and fold. The
    caller passes only that fold's outer-train rows, so outer-test labels
    cannot enter hyperparameter selection.
    """
    db_name = f"ragtruth_{study_key}_opt.db"
    storage_url = f"sqlite:///{os.path.join(RESULT_DIR, db_name)}"
    study_name = f"ragtruth_{study_key}_opt"

    print(f"\n🔍 [Optuna] Storage: {storage_url}")
    
    def objective(trial):
        param = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'n_estimators': 1000,
            'n_jobs': 1, 
            'random_state': RANDOM_STATE,
            'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.02, 0.05, 0.1]),
            'max_depth': trial.suggest_categorical('max_depth', [4, 5, 6, 7]),
            'subsample': trial.suggest_categorical('subsample', [0.6, 0.7, 0.8]),
            'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.7, 0.8, 0.9]),
            'gamma': trial.suggest_categorical('gamma', [0.1, 0.2, 0.5]),
            'reg_alpha': trial.suggest_categorical('reg_alpha', [0.01, 0.1, 0.5]),
            'reg_lambda': trial.suggest_categorical('reg_lambda', [1, 1.5, 2]),
        }
        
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
    print(f"   Existing completed trials: {completed_trials}/{n_trials}")
    
    if completed_trials < n_trials:
        print("   🚀 Running remaining trials...")
        study.optimize(objective, n_trials=n_trials - completed_trials, n_jobs=1, show_progress_bar=True)
        print("   ✅ Optimization finished.")
    else:
        print("   ⚡ Sufficient trials found. Loading best params.")

    artifact_dir = os.path.join(RESULT_DIR, "optuna_artifacts", study_key)
    os.makedirs(artifact_dir, exist_ok=True)
    study.trials_dataframe().to_csv(os.path.join(artifact_dir, "trials.csv"), index=False)
    with open(os.path.join(artifact_dir, "best_params.json"), "w") as handle:
        json.dump(
            {
                "study_name": study_name,
                "n_complete_trials": len(
                    [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
                ),
                "best_value": study.best_value,
                "best_params": study.best_params,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    print(f"   🏆 Best Params: {study.best_params}")
    return study.best_params

def save_result_row(model_name, seed, metrics):
    if not os.path.exists(SUMMARY_CSV_PATH):
        with open(SUMMARY_CSV_PATH, 'w') as f:
            f.write("Model,Seed,F1,AUC,Precision,Recall\n")
            
    with open(SUMMARY_CSV_PATH, 'a') as f:
        f.write(f"{model_name},{seed},{metrics['f1']:.4f},{metrics['auc']:.4f},{metrics['precision']:.4f},{metrics['recall']:.4f}\n")

# ==========================================
# 4. Training Strategies (Ensemble)
# ==========================================

# Strategy A: Standard Train/Test (7b, 13b)
def train_standard_strategy(question_df, model_key, full_model_name):
    print(f"\n⚙️ Executing STRATEGY A (Train/Test) with Ensemble for {model_key}")
    
    train_df = question_df[question_df['split'] == 'train'].copy()
    test_df = question_df[question_df['split'] == 'test'].copy()
    
    feat_cols = [c for c in train_df.columns if c not in ['source_id', 'split', 'hallucination_label']]
    X_train = train_df[feat_cols].values
    y_train = train_df['hallucination_label'].values
    X_test = test_df[feat_cols].values
    y_test = test_df['hallucination_label'].values

    # 1. Get best hyperparameters from the persistent Optuna study.
    best_params = run_optuna_search(X_train, y_train, f"{model_key}_standard")

    results = []
    seeds = [1, 2, 3, 4, 5] # Outer Seeds

    # 2. Run 5 outer seeds.
    for outer_seed in tqdm(seeds, desc="Outer Seeds (Ensemble)"):
        set_seed(outer_seed)

        member_preds = []
        member_probs = []

        # 3. Train ENSEMBLE_SIZE members per outer seed.
        for i in range(ENSEMBLE_SIZE):
            # Unique member seed derived from (outer_seed, member_index).
            member_seed = outer_seed * 1000 + i

            # Member-specific train/val split so each member sees a slightly different view.
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=member_seed, stratify=y_train
            )

            model = xgb.XGBClassifier(
                **best_params,
                n_estimators=1000,
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=member_seed, # distinct init seed
                n_jobs=1,
                callbacks=[EarlyStopping(rounds=50, save_best=True)]
            )

            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

            member_preds.append(model.predict(X_test))
            member_probs.append(model.predict_proba(X_test)[:, 1])

        # 4. Retain the submitted Protocol-I aggregation rule.
        stacked_preds = np.asarray(member_preds)
        hard_votes, _ = mode(stacked_preds, axis=0)
        final_preds = hard_votes.ravel() if hard_votes.ndim > 1 else hard_votes
        final_probs = np.mean(np.asarray(member_probs), axis=0)
        
        metrics = {
            'f1': f1_score(y_test, final_preds),
            'auc': roc_auc_score(y_test, final_probs),
            'precision': precision_score(y_test, final_preds),
            'recall': recall_score(y_test, final_preds)
        }
        results.append(metrics)
        save_result_row(full_model_name, outer_seed, metrics)
        
    return pd.DataFrame(results)

# Strategy B: 20-Fold CV (8b)
def train_kfold_strategy(question_df, model_key, full_model_name):
    print(f"\n⚙️ Executing STRATEGY B (20-Fold CV) with Ensemble for {model_key}")
    
    target_df = question_df[question_df['split'] == 'test'].copy()
    feat_cols = [c for c in target_df.columns if c not in ['source_id', 'split', 'hallucination_label']]
    X_full = target_df[feat_cols].values
    y_full = target_df['hallucination_label'].values

    results = []
    seeds = [1, 2, 3, 4, 5] # Outer Seeds

    for outer_seed in tqdm(seeds, desc="Outer Seeds (Ensemble)"):
        set_seed(outer_seed)
        skf = StratifiedKFold(n_splits=20, shuffle=True, random_state=outer_seed)
        
        all_preds, all_probs, all_true = [], [], []
        
        # 20 Fold Loop
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full)):
            X_tr_fold, y_tr_fold = X_full[train_idx], y_full[train_idx]
            X_te_fold, y_te_fold = X_full[test_idx], y_full[test_idx]

            # Hyperparameters are selected independently inside outer-train.
            # X_te_fold and y_te_fold are never passed to the Optuna objective.
            study_key = f"{model_key}_strict_nested_seed{outer_seed}_fold{fold_idx:02d}"
            best_params = run_optuna_search(X_tr_fold, y_tr_fold, study_key)

            fold_member_probs = []
            
            # Ensemble Loop inside Fold
            for i in range(ENSEMBLE_SIZE):
                # Unique member seed across (outer_seed, fold, member).
                member_seed = outer_seed * 10000 + fold_idx * 100 + i

                # Member-specific train/val split.
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_tr_fold, y_tr_fold, test_size=0.15, random_state=member_seed, stratify=y_tr_fold
                )
                
                model = xgb.XGBClassifier(
                    **best_params,
                    n_estimators=1000,
                    objective='binary:logistic',
                    eval_metric='logloss',
                    random_state=member_seed,
                    n_jobs=1,
                    callbacks=[EarlyStopping(rounds=50, save_best=True)]
                )
                
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                
                fold_member_probs.append(model.predict_proba(X_te_fold)[:, 1])

            # Average member probabilities, then apply the fixed threshold.
            final_fold_preds, final_fold_probs = aggregate_member_probabilities(fold_member_probs)
            
            all_preds.extend(final_fold_preds)
            all_probs.extend(final_fold_probs)
            all_true.extend(y_te_fold)

        # Calculate metrics for the whole CV run (one outer seed)
        metrics = {
            'f1': f1_score(all_true, all_preds),
            'auc': roc_auc_score(all_true, all_probs),
            'precision': precision_score(all_true, all_preds),
            'recall': recall_score(all_true, all_preds)
        }
        results.append(metrics)
        save_result_row(full_model_name, outer_seed, metrics)

    return pd.DataFrame(results)

# ==========================================
# 5. Main Execution
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default="8b", 
                        choices=['7b', '8b', '13b', 'mistral-7B-instruct'],
                        help="Choose model version")
    
    if 'ipykernel' in sys.modules:
        args = parser.parse_args(args=[])
    else:
        args = parser.parse_args()
    
    model_key = args.model_name
    full_model_name = MODEL_MAP[model_key]

    # 1. Load Data
    question_df = load_and_process_data(model_key, full_model_name)
    
    # 2. Select Strategy
    if model_key == '8b':
        res_df = train_kfold_strategy(question_df, model_key, full_model_name)
    else:
        res_df = train_standard_strategy(question_df, model_key, full_model_name)
    
    # 3. Report
    print("\n" + "="*40)
    print(f"📊 Final Ensemble Results for {full_model_name}")
    print("   (Mean ± Std over 5 Outer Seeds)")
    print("="*40)
    
    stats = res_df.agg(['mean', 'std'])
    
    display_df = pd.DataFrame({
        'Metric': stats.columns,
        'Score': [f"{stats.loc['mean', c]:.4f} ± {stats.loc['std', c]:.4f}" for c in stats.columns]
    })
    
    display(display_df)
    print(f"\nDetailed CSV saved to: {SUMMARY_CSV_PATH}")

if __name__ == "__main__":
    main()
