"""Synthetic identity tests for the separate App and Scanner model contracts.

These tests freeze the feature names/order and model-version boundary without
using market data, fitting a model, or asserting that either model performs
better. App and Scanner are intentionally not required to share features.
"""
import ast
from pathlib import Path

from model_artifacts import model_matches_contract


ROOT = Path(__file__).resolve().parents[1]

APP_FEATURES_EXPECTED = (
    "Return_1", "Return_5", "Dev_SMA20", "Dev_EMA200", "Dev_EMA20_200",
    "Vol_Ratio", "RSI", "RSI_Diff", "MACD_Hist_Ratio", "BB_PctB", "ADX",
    "ATR_Ratio", "Upper_Wick_Ratio", "Lower_Wick_Ratio", "Stoch_K", "CCI", "ROC",
)
SCANNER_FEATURES_EXPECTED = (
    "Return_1", "Return_5", "Dev_SMA20", "Dev_EMA20", "Dev_EMA200",
    "RSI", "RSI_Diff", "MACD_Hist_Ratio", "BB_PctB", "ADX", "ATR_Ratio",
    "Upper_Wick_Ratio", "Lower_Wick_Ratio", "Stoch_K", "CCI", "ROC",
)


class FakeFittedModel:
    def __init__(self, feature_names):
        self.feature_names_in_ = list(feature_names)
        self.n_features_in_ = len(feature_names)
        self.classes_ = [-1, 0, 1]


def _literal_assignment(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return ast.literal_eval(node.value)
    raise AssertionError(f"{name} assignment not found in {path}")


def _contracts():
    app_features = _literal_assignment("app.py", "FEATURE_COLUMNS")
    scanner_features = _literal_assignment("scanner.py", "FEATURE_COLUMNS")
    app_version = _literal_assignment("app.py", "MODEL_VERSION")
    scanner_version = _literal_assignment("scanner.py", "MODEL_VERSION")
    return app_features, scanner_features, app_version, scanner_version


def test_app_and_scanner_contracts_are_distinct_and_versioned():
    app_features, scanner_features, app_version, scanner_version = _contracts()

    assert tuple(app_features) == APP_FEATURES_EXPECTED
    assert tuple(scanner_features) == SCANNER_FEATURES_EXPECTED
    assert app_version == 11
    assert scanner_version == 24
    assert app_features != scanner_features
    assert "Dev_EMA20_200" in app_features
    assert "Vol_Ratio" in app_features
    assert "Dev_EMA20" in scanner_features
    assert "Vol_Ratio" not in scanner_features
    assert "Dev_EMA20_200" not in scanner_features


def test_app_artifact_contract_cannot_be_loaded_as_scanner():
    app_features, scanner_features, _, _ = _contracts()
    app_model = FakeFittedModel(app_features)

    assert model_matches_contract(
        app_model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )
    assert not model_matches_contract(
        app_model,
        expected_features=scanner_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_scanner_artifact_contract_cannot_be_loaded_as_app():
    app_features, scanner_features, _, _ = _contracts()
    scanner_model = FakeFittedModel(scanner_features)

    assert model_matches_contract(
        scanner_model,
        expected_features=scanner_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )
    assert not model_matches_contract(
        scanner_model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_same_feature_count_with_different_order_is_rejected():
    app_features, _, _, _ = _contracts()
    reordered = list(app_features)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    model = FakeFittedModel(app_features)

    assert not model_matches_contract(
        model,
        expected_features=reordered,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )

def test_artifact_without_feature_names_is_rejected():
    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    del model.feature_names_in_

    assert not model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_missing_a_required_class_is_rejected():
    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    model.classes_ = [-1, 1]

    assert not model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_boolean_class_is_rejected_even_though_bool_equals_int():
    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    model.classes_ = [-1, 0, True]

    assert not model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_duplicate_class_label_is_rejected():
    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    model.classes_ = [-1, 0, 1, 1]

    assert not model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_float_class_labels_are_rejected():
    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    model.classes_ = [-1.0, 0.0, 1.0]

    assert not model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_accepts_permuted_numpy_integer_class_labels():
    import numpy as np

    app_features, _, _, _ = _contracts()
    model = FakeFittedModel(app_features)
    model.classes_ = np.asarray([1, -1, 0], dtype=np.int64)

    assert model_matches_contract(
        model,
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )


def test_artifact_with_wrong_estimator_type_is_rejected():
    app_features, _, _, _ = _contracts()

    assert not model_matches_contract(
        object(),
        expected_features=app_features,
        allowed_classes=(-1, 0, 1),
        model_type=FakeFittedModel,
    )

