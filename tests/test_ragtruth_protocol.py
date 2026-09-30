"""Regression checks for the leakage-free RAGTruth detection protocol."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "code" / "3_detect_ragtruth.py"


def function_node(name: str) -> ast.FunctionDef:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def source_segment(node: ast.AST) -> str:
    source = SCRIPT.read_text(encoding="utf-8")
    return ast.get_source_segment(source, node) or ""


def load_script_module():
    specification = importlib.util.spec_from_file_location("detect_ragtruth", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
    return module


def test_llama3_search_is_nested_inside_each_outer_fold() -> None:
    function = function_node("train_kfold_strategy")
    source = source_segment(function)

    assert "run_optuna_search(X_full, y_full" not in source
    assert "run_optuna_search(X_tr_fold, y_tr_fold" in source
    assert "strict_nested_seed{outer_seed}_fold{fold_idx:02d}" in source


def test_llama3_binary_predictions_use_mean_probability_threshold() -> None:
    standard = source_segment(function_node("train_standard_strategy"))
    assert "aggregate_member_probabilities(member_probs)" not in standard
    assert "mode(" in standard

    nested = source_segment(function_node("train_kfold_strategy"))
    assert "aggregate_member_probabilities(fold_member_probs)" in nested
    assert "mode(" not in nested

    module = load_script_module()
    probabilities = np.asarray([[0.99], [0.49], [0.49], [0.49], [0.49]])
    predictions, averaged = module.aggregate_member_probabilities(probabilities)
    np.testing.assert_allclose(averaged, [0.59], rtol=0, atol=1e-15)
    assert predictions.tolist() == [1]


def test_optuna_artifacts_are_persisted_per_study() -> None:
    source = source_segment(function_node("run_optuna_search"))
    assert "best_params.json" in source
    assert "trials.csv" in source
