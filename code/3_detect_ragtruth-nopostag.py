import pandas as pd
import numpy as np
import glob
import os
import argparse
import sys
import warnings
import random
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

# ==========================================
# 2. Data Processing (Updated for Ablation)
# ==========================================
def load_and_process_data(model_key, full_model_name, feature_mode):
    print(f"\n📥 [Data] Loading for: {full_model_name} | Mode: {feature_mode} ...")
    
    file_pattern = os.path.join(BASE_DIR, f"attribution_feature_{full_model_name}_proc_*.csv")
    files = sorted(glob.glob(file_pattern))
    if not files:
        sys.exit(f"❌ Error: No files found for {file_pattern}")
        
    df_list = [pd.read_csv(f, dtype={'source_id': str}) for f in files]
    attribution_df = pd.concat(df_list, ignore_index=True)

    # Extract label and split info.
    base_info = attribution_df[['source_id', 'split', 'hallucination_label']].drop_duplicates(subset='source_id').set_index('source_id')
    
    final_features = pd.DataFrame()

    # -------------------------------------------
    # MODE A: POS Tags (Original High-Dim)
    # -------------------------------------------
    if feature_mode == 'pos':
        pos_file = os.path.join(BASE_DIR, f"pos_tags_{full_model_name}.csv")
        if not os.path.exists(pos_file):
            sys.exit(f"❌ Error: POS file missing {pos_file}")
        pos_df = pd.read_csv(pos_file, dtype={'source_id': str})

        merged_df = pd.merge(attribution_df, pos_df[['source_id', 'token_index', 'pos_tag']], 
                             on=['source_id', 'token_index'], how='left')
        
        merged_df = merged_df.drop_duplicates(subset=['source_id', 'token_index'], keep='first')
        filtered_df = merged_df[merged_df['pos_tag'].isin(MASTER_POS_TAG_LIST)].copy()
        
        grouped = filtered_df.groupby(['source_id', 'pos_tag'])[ATTRIBUTION_FEATURES].mean()
        unstacked = grouped.unstack(level='pos_tag')
        
        if not unstacked.empty:
            unstacked.columns = [f'{feature}_{pos.lower()}' for feature, pos in unstacked.columns]
        
        # Fill in any POS tag that never appeared.
        all_feature_columns = [f'{attr}_{pos.lower()}' for pos in MASTER_POS_TAG_LIST for attr in ATTRIBUTION_FEATURES]
        final_features = unstacked.reindex(columns=all_feature_columns, fill_value=0.0)

    # -------------------------------------------
    # MODE B: Global Mean (7 Features)
    # -------------------------------------------
    elif feature_mode == 'mean':
        print("   👉 Aggregation: Global Mean (No POS)")
        grouped = attribution_df.groupby('source_id')[ATTRIBUTION_FEATURES].mean()
        grouped.columns = [f'{col}_mean' for col in grouped.columns]
        final_features = grouped

    # -------------------------------------------
    # MODE C: Global Mean + Std (14 Features)
    # -------------------------------------------
    elif feature_mode == 'mean_std':
        print("   👉 Aggregation: Global Mean + Std (No POS)")
        grouped = attribution_df.groupby('source_id')[ATTRIBUTION_FEATURES].agg(['mean', 'std'])
        # Flatten column names.
        grouped.columns = [f'{col[0]}_{col[1]}' for col in grouped.columns]
        # std is NaN for samples with a single token.
        final_features = grouped.fillna(0)

    else:
        sys.exit(f"❌ Unknown feature_mode: {feature_mode}")

    # Merge Label and Features
    question_df = pd.merge(base_info, final_features, left_index=True, right_index=True, how='left')
    
    # Fill remaining NaNs
    feat_cols = final_features.columns.tolist()
    question_df[feat_cols] = question_df[feat_cols].fillna(0.0)
    question_df = question_df.reset_index()
    
    print(f"✅ Data prepared. Shape: {question_df.shape}")
    print(f"   Feature Count: {len(feat_cols)}")
    return question_df

# ==========================================
# 3. Optuna Optimization (Mode Aware)
# ==========================================
def run_optuna_search(X, y, model_short_name, feature_mode, n_trials=50):
    """
    Runs Optuna search and saves to SQLite DB. 
    DB name includes feature_mode to ensure fresh params for new features.
    """
    db_name = f"ragtruth_{model_short_name}_{feature_mode}_opt.db"
    storage_url = f"sqlite:///{os.path.join(RESULT_DIR, db_name)}"
    study_name = f"ragtruth_{model_short_name}_{feature_mode}_opt"

    print(f"\n🔍 [Optuna] Storage: {storage_url}")
    
    def objective(trial):
        param = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'n_estimators': 1000,
            'n_jobs': 1, 
            'random_state': RANDOM_STATE,
            'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.02, 0.05, 0.1]),
            # Depth range is unchanged across feature modes; shallow enough for low-dim ablations.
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

    print(f"   🏆 Best Params: {study.best_params}")
    return study.best_params

def save_result_row(model_name, feature_mode, seed, metrics):
    if not os.path.exists(SUMMARY_CSV_PATH):
        with open(SUMMARY_CSV_PATH, 'w') as f:
            f.write("Model,FeatureMode,Seed,F1,AUC,Precision,Recall\n")
            
    with open(SUMMARY_CSV_PATH, 'a') as f:
        f.write(f"{model_name},{feature_mode},{seed},{metrics['f1']:.4f},{metrics['auc']:.4f},{metrics['precision']:.4f},{metrics['recall']:.4f}\n")

# ==========================================
# 4. Training Strategies (Ensemble)
# ==========================================

# Strategy A: Standard Train/Test (7b, 13b)
def train_standard_strategy(question_df, model_key, full_model_name, feature_mode):
    print(f"\n⚙️ Executing STRATEGY A (Train/Test) | Mode: {feature_mode}")
    
    train_df = question_df[question_df['split'] == 'train'].copy()
    test_df = question_df[question_df['split'] == 'test'].copy()
    
    feat_cols = [c for c in train_df.columns if c not in ['source_id', 'split', 'hallucination_label']]
    X_train = train_df[feat_cols].values
    y_train = train_df['hallucination_label'].values
    X_test = test_df[feat_cols].values
    y_test = test_df['hallucination_label'].values

    # 1. Optuna search (DB name includes feature_mode).
    best_params = run_optuna_search(X_train, y_train, model_key, feature_mode)

    results = []
    seeds = [1, 2, 3, 4, 5] # Outer Seeds

    # 2. Run 5 outer seeds.
    for outer_seed in tqdm(seeds, desc="Outer Seeds (Ensemble)"):
        set_seed(outer_seed)

        member_preds = []
        member_probs = []

        # 3. Train ENSEMBLE_SIZE members per outer seed.
        for i in range(ENSEMBLE_SIZE):
            member_seed = outer_seed * 1000 + i
            
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=member_seed, stratify=y_train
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
            
            member_preds.append(model.predict(X_test))
            member_probs.append(model.predict_proba(X_test)[:, 1])
        
        # 4. Aggregate Results
        stacked_preds = np.array(member_preds)
        stacked_probs = np.array(member_probs)
        
        hard_votes, _ = mode(stacked_preds, axis=0)
        final_preds = hard_votes.ravel() if hard_votes.ndim > 1 else hard_votes
        final_probs = np.mean(stacked_probs, axis=0)
        
        metrics = {
            'f1': f1_score(y_test, final_preds),
            'auc': roc_auc_score(y_test, final_probs),
            'precision': precision_score(y_test, final_preds),
            'recall': recall_score(y_test, final_preds)
        }
        results.append(metrics)
        save_result_row(full_model_name, feature_mode, outer_seed, metrics)
        
    return pd.DataFrame(results)

# Strategy B: 20-Fold CV (8b)
def train_kfold_strategy(question_df, model_key, full_model_name, feature_mode):
    print(f"\n⚙️ Executing STRATEGY B (20-Fold CV) | Mode: {feature_mode}")
    
    target_df = question_df[question_df['split'] == 'test'].copy()
    feat_cols = [c for c in target_df.columns if c not in ['source_id', 'split', 'hallucination_label']]
    X_full = target_df[feat_cols].values
    y_full = target_df['hallucination_label'].values

    # 1. Optuna search (DB name includes feature_mode).
    best_params = run_optuna_search(X_full, y_full, model_key, feature_mode)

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
            
            fold_member_preds = []
            fold_member_probs = []
            
            # Ensemble Loop inside Fold
            for i in range(ENSEMBLE_SIZE):
                member_seed = outer_seed * 10000 + fold_idx * 100 + i
                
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
                
                fold_member_preds.append(model.predict(X_te_fold))
                fold_member_probs.append(model.predict_proba(X_te_fold)[:, 1])
            
            stacked_preds = np.array(fold_member_preds)
            stacked_probs = np.array(fold_member_probs)
            
            hard_votes, _ = mode(stacked_preds, axis=0)
            final_fold_preds = hard_votes.ravel() if hard_votes.ndim > 1 else hard_votes
            final_fold_probs = np.mean(stacked_probs, axis=0)
            
            all_preds.extend(final_fold_preds)
            all_probs.extend(final_fold_probs)
            all_true.extend(y_te_fold)

        metrics = {
            'f1': f1_score(all_true, all_preds),
            'auc': roc_auc_score(all_true, all_probs),
            'precision': precision_score(all_true, all_preds),
            'recall': recall_score(all_true, all_preds)
        }
        results.append(metrics)
        save_result_row(full_model_name, feature_mode, outer_seed, metrics)

    return pd.DataFrame(results)

# ==========================================
# 5. Main Execution
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default="8b", 
                        choices=['7b', '8b', '13b', 'mistral-7B-instruct'],
                        help="Choose model version")
    parser.add_argument('--feature_mode', type=str, default="pos",
                        choices=['pos', 'mean', 'mean_std'],
                        help="Choose feature aggregation mode: 'pos' (original), 'mean', or 'mean_std'")
    
    if 'ipykernel' in sys.modules:
        args = parser.parse_args(args=[])
    else:
        args = parser.parse_args()
    
    model_key = args.model_name
    feature_mode = args.feature_mode
    full_model_name = MODEL_MAP[model_key]

    # 1. Load Data (Pass feature_mode)
    question_df = load_and_process_data(model_key, full_model_name, feature_mode)
    
    # 2. Select Strategy
    if model_key == '8b':
        res_df = train_kfold_strategy(question_df, model_key, full_model_name, feature_mode)
    else:
        res_df = train_standard_strategy(question_df, model_key, full_model_name, feature_mode)
    
    # 3. Report
    print("\n" + "="*40)
    print(f"📊 Final Results: {full_model_name} | Mode: {feature_mode}")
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