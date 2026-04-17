import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, LeaveOneOut
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from tqdm.auto import tqdm
import warnings
import glob
import os
import optuna
import random
import argparse
from scipy.stats import mode

# =============================================================================
#   Global config
# =============================================================================
warnings.filterwarnings('ignore', category=FutureWarning)
os.makedirs("./results", exist_ok=True)
os.makedirs("./figs", exist_ok=True)  # where SHAP plots are saved

# CLI
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="8b", help="Model version: 7b, 13b, or 8b")
args = parser.parse_args()

# Fixed parameters
BASE_DIR = "./attribution_results_dolly"
SUMMARY_CSV_PATH = './dolly_results.csv'
ENSEMBLE_SIZE = 5  # number of base learners per ensemble

# Model configuration
if args.model == "7b":
    MODEL_NAME = "llama-2-7b-chat"
    MODEL_SHORT_NAME = "dolly_7b"
elif args.model == "13b":
    MODEL_NAME = "llama-2-13b-chat"
    MODEL_SHORT_NAME = "dolly_13b"
elif args.model == "8b":
    MODEL_NAME = "llama-3-8b-instruct"
    MODEL_SHORT_NAME = "dolly_8b"
else:
    raise ValueError(f"Unsupported model: {args.model}")

# Initialise the summary CSV header when it does not already exist.
if not os.path.exists(SUMMARY_CSV_PATH):
    with open(SUMMARY_CSV_PATH, 'w', encoding='utf-8-sig') as f:
        f.write("Model,Seed,F1,AUC,Precision,Recall\n")

# =============================================================================
#   Core functions
# =============================================================================

def load_data_for_model(model_name):
    """Load and preprocess attribution + POS features for the given model."""
    print(f"\n[Data Load] Loading data for model: {model_name} ...")

    # 1. Attribution CSVs
    attribution_file_pattern = os.path.join(BASE_DIR, f"attribution_feature_{model_name}_proc_*.csv")
    attribution_files = sorted(glob.glob(attribution_file_pattern))

    if not attribution_files:
        raise FileNotFoundError(f"No attribution files found for model {model_name}: {attribution_file_pattern}")

    attribution_df_list = [pd.read_csv(f, dtype={'source_id': str}) for f in attribution_files]
    attribution_df = pd.concat(attribution_df_list, ignore_index=True)

    # 2. POS tags
    pos_tag_file = os.path.join(BASE_DIR, f"pos_tags_{model_name}.csv")
    if not os.path.exists(pos_tag_file):
        raise FileNotFoundError(f"POS-tag file not found: {pos_tag_file}")

    pos_df = pd.read_csv(pos_tag_file, dtype={'source_id': str})
    pos_tags_to_merge = pos_df[['source_id', 'token_index', 'pos_tag']]

    # 3. Join attribution and POS.
    merged_df = pd.merge(attribution_df, pos_tags_to_merge, on=['source_id', 'token_index'], how='left')

    # 4. Feature aggregation per (source_id, POS).
    pos_tag_list = ['AUX', 'DET', 'NOUN', 'ADP', 'SPACE', 'NUM', 'CCONJ', 'ADV', 'PUNCT',
                    'VERB', 'PROPN', 'X', 'INTJ', 'PRON', 'ADJ', 'SCONJ', 'PART', 'SYM']
    attribution_features = ['initial_prob', 'ln_contrib', 'ffn_contrib', 'query_contrib',
                            'rag_contrib', 'past_contrib', 'self_contrib']

    question_level_data = []
    grouped = merged_df.groupby('source_id')

    for source_id, group in grouped:
        row = {
            'source_id': source_id,
            'split': group['split'].iloc[0],
            'hallucination_label': group['hallucination_label'].iloc[0]
        }

        pos_groups = group.groupby('pos_tag')

        for pos_tag in pos_tag_list:
            if pos_tag in pos_groups.groups:
                pos_tokens = pos_groups.get_group(pos_tag)
                for attr_feature in attribution_features:
                    feature_name = f"{attr_feature}_{pos_tag.lower()}"
                    row[feature_name] = pos_tokens[attr_feature].mean()
            else:
                for attr_feature in attribution_features:
                    feature_name = f"{attr_feature}_{pos_tag.lower()}"
                    row[feature_name] = 0.0

        question_level_data.append(row)

    question_df = pd.DataFrame(question_level_data).fillna(0)
    test_question_df = question_df[question_df['split'] == 'test'].copy().reset_index(drop=True)

    print(f"Data ready: {model_name}, test-set size: {test_question_df.shape[0]}")
    return test_question_df


def draw_feature_importance(final_model, feature_columns, train_question_df, model_name):
    """Save a SHAP summary plot for one of the ensemble members (for reference)."""
    import shap
    import matplotlib.pyplot as plt

    TOP_K_FEATURES = 10

    def transform_feature_name(name):
        name = name.replace('_contrib', '')
        parts = name.split('_', 1)
        if len(parts) == 2:
            return f"{parts[0].upper()}_{parts[1].upper()}"
        else:
            return name

    transformed_feature_columns = [transform_feature_name(col) for col in feature_columns]
    train_question_df_transformed = train_question_df[feature_columns].copy()
    train_question_df_transformed.columns = transformed_feature_columns

    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(train_question_df[feature_columns])

    plt.figure()
    shap.summary_plot(shap_values, train_question_df_transformed, max_display=TOP_K_FEATURES, show=False)
    plt.savefig(f'./figs/dolly_{model_name}_ensemble_sample.png', dpi=300, bbox_inches='tight')
    plt.close()


def evaluate_ensemble_configuration(model_name, model_short_name, data_df, outer_seed):
    """
    Leave-one-out evaluation: inside each fold we train ENSEMBLE_SIZE XGBoost
    models, predict via hard voting, and compute AUC from the mean probability.
    """
    base_study_name = f"{model_short_name}_ultimate_nested_optimization_trials"
    db_filename = f"new_{base_study_name}.db"

    storage_path = f"sqlite:///./results/{db_filename}"
    db_file_path = f"./results/{db_filename}"

    if not os.path.exists(db_file_path):
        return {"status": "error", "msg": f"DB Missing: {db_filename}"}

    feature_columns = [col for col in data_df.columns if col not in ['source_id', 'split', 'hallucination_label']]
    X_full = data_df[feature_columns].values
    y_full = data_df['hallucination_label'].values
    N_FOLDS = X_full.shape[0]

    all_preds_hard = []  # hard-voted predictions
    all_probs_soft = []  # averaged probabilities (used for AUC)
    all_true_labels = []

    loo = LeaveOneOut()

    # LOO loop
    for fold_idx, (train_idx, test_idx) in enumerate(tqdm(loo.split(X_full), total=N_FOLDS, desc=f"LOO (Seed {outer_seed})")):
        study_name = f"nested_fold_{fold_idx}"
        try:
            study = optuna.load_study(study_name=study_name, storage=storage_path)
            best_params = study.best_params
        except Exception:
            # Defensive: skip folds whose Optuna study is missing.
            print(f"Warning: failed to load study for fold {fold_idx}")
            continue

        X_train_full, y_train_full = X_full[train_idx], y_full[train_idx]
        X_test_fold, y_test_fold = X_full[test_idx], y_full[test_idx]

        count_positive = np.sum(y_train_full == 1)
        count_negative = np.sum(y_train_full == 0)
        scale_pos_weight = count_negative / count_positive if count_positive > 0 else 1

        # ==================== ENSEMBLE LOGIC ====================
        ensemble_member_probs = []  # prob predictions from each ensemble member
        ensemble_member_preds = []  # 0/1 predictions from each ensemble member

        last_trained_model = None  # retained only for SHAP plotting

        for member_idx in range(ENSEMBLE_SIZE):
            # Unique seed per (outer_seed, fold, member) so every member sees a
            # slightly different view of the data.
            current_member_seed = (outer_seed * 1000) + (fold_idx * 10) + member_idx

            try:
                X_train_split, X_eval, y_train_split, y_eval = train_test_split(
                    X_train_full, y_train_full, test_size=0.45,
                    random_state=current_member_seed,
                    stratify=y_train_full
                )
            except ValueError:
                X_train_split, X_eval, y_train_split, y_eval = train_test_split(
                    X_train_full, y_train_full, test_size=0.45,
                    random_state=current_member_seed
                )

            model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=current_member_seed,  # per-member init seed
                n_jobs=1,
                scale_pos_weight=scale_pos_weight,
                **best_params
            )

            model.fit(X_train_split, y_train_split, eval_set=[(X_eval, y_eval)], verbose=False)

            prob = model.predict_proba(X_test_fold)[0, 1]
            pred = model.predict(X_test_fold)[0]

            ensemble_member_probs.append(prob)
            ensemble_member_preds.append(pred)
            last_trained_model = model

        # ==================== VOTING LOGIC ====================

        # Averaged probability -> AUC
        avg_prob = np.mean(ensemble_member_probs)

        # Hard voting (majority)
        vote_result = mode(ensemble_member_preds, keepdims=False)
        hard_pred = vote_result.mode
        if isinstance(hard_pred, np.ndarray):
            hard_pred = hard_pred[0]  # scipy.stats.mode may return an array

        all_true_labels.append(y_test_fold[0])
        all_probs_soft.append(avg_prob)
        all_preds_hard.append(hard_pred)

    # Draw SHAP once after the LOO loop.
    if last_trained_model is not None and outer_seed == 1:
        draw_feature_importance(last_trained_model, feature_columns, data_df, model_name)

    # Compute metrics.
    if len(all_true_labels) == N_FOLDS:

        # F1 / precision / recall use the hard vote; AUC uses mean probability.
        result = {
            "f1": f1_score(all_true_labels, all_preds_hard),
            "auc": roc_auc_score(all_true_labels, all_probs_soft),
            "precision": precision_score(all_true_labels, all_preds_hard, zero_division=0),
            "recall": recall_score(all_true_labels, all_preds_hard, zero_division=0)
        }

        return {"status": "success", "result": result}
    else:
        return {"status": "incomplete", "msg": f"Only {len(all_true_labels)}/{N_FOLDS} folds completed"}

# =============================================================================
#   Main
# =============================================================================

def main():
    print("Starting evaluation (ensemble mode with hard voting)...")
    print(f"Model: {MODEL_NAME} ({MODEL_SHORT_NAME})")
    print(f"Ensemble Size: {ENSEMBLE_SIZE}")

    try:
        current_df = load_data_for_model(MODEL_NAME)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Five outer seeds for significance testing.
    outer_seeds = [6, 7, 8, 9, 10]

    for seed in outer_seeds:
        print(f"\nRunning outer seed: {seed}")

        # Global seeds (numpy / python random); XGBoost uses its own random_state.
        np.random.seed(seed)
        random.seed(seed)

        result_pkg = evaluate_ensemble_configuration(MODEL_NAME, MODEL_SHORT_NAME, current_df, seed)

        if result_pkg["status"] == "success":
            res = result_pkg["result"]

            print(f"  [Seed {seed}] F1: {res['f1']:.4f} | AUC: {res['auc']:.4f} | P: {res['precision']:.4f} | R: {res['recall']:.4f}")

            with open(SUMMARY_CSV_PATH, "a") as f:
                f.write(f"{MODEL_NAME},{seed},{res['f1']},{res['auc']},{res['precision']},{res['recall']}\n")

        elif result_pkg["status"] == "error":
            print(f"Error: {result_pkg['msg']}")

        elif result_pkg["status"] == "incomplete":
            print(f"Incomplete: {result_pkg['msg']}")

    print(f"\nAll evaluations finished. Summary saved to: {SUMMARY_CSV_PATH}")

if __name__ == "__main__":
    main()
