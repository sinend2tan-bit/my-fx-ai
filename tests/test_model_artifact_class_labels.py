"""Malformed persisted class-label contract tests without market data."""
import numpy as np
import pytest

from model_artifacts import model_matches_contract


class FakeFittedModel:
    def __init__(self, classes):
        self.feature_names_in_ = ["feature_a", "feature_b"]
        self.n_features_in_ = 2
        self.classes_ = classes


def _matches(classes, *, allowed=(-1, 0, 1), require_all_classes=True):
    return model_matches_contract(
        FakeFittedModel(classes),
        expected_features=("feature_a", "feature_b"),
        allowed_classes=allowed,
        model_type=FakeFittedModel,
        require_all_classes=require_all_classes,
    )


@pytest.mark.parametrize(
    "classes",
    [
        [-1, 0, 1, 1],
        [-1, 0, 0],
        [-1, -1, 0, 1],
    ],
)
def test_duplicate_class_labels_are_rejected(classes):
    assert not _matches(classes)


@pytest.mark.parametrize(
    "classes",
    [
        [-1.0, 0.0, 1.0],
        [-1, 0, 1.0],
    ],
)
def test_float_class_labels_are_rejected(classes):
    assert not _matches(classes)


def test_boolean_class_labels_are_rejected():
    assert not _matches([-1, 0, True])


def test_duplicate_classes_are_rejected_when_all_classes_are_not_required():
    assert not _matches([-1, 0, 0], require_all_classes=False)


@pytest.mark.parametrize(
    "allowed",
    [
        (-1, 0, 1.0),
        (-1, 0, 1, 1),
        (False, 0, 1),
    ],
)
def test_allowed_class_domain_must_be_unique_integral_non_boolean(allowed):
    assert not _matches([-1, 0, 1], allowed=allowed)


def test_exact_unique_integral_classes_are_accepted():
    assert _matches([-1, 0, 1])


def test_numpy_integer_class_labels_are_accepted():
    assert _matches(
        [np.int64(-1), np.int64(0), np.int64(1)],
        allowed=(np.int64(-1), np.int64(0), np.int64(1)),
    )
