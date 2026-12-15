"""Strict compatibility checks for persisted sklearn model artifacts.

This module is deliberately independent of Streamlit and training logic so its
contract can be tested without importing the UI application.
"""

from numbers import Integral


def model_matches_contract(
    model,
    *,
    expected_features,
    allowed_classes,
    model_type,
    require_all_classes=True,
):
    """Return True only when a fitted model matches its feature/class contract.

    Feature names are mandatory: feature count alone cannot prove that a
    persisted model was trained with the current feature order.
    """
    if not isinstance(model, model_type):
        return False

    try:
        features = list(expected_features)
        classes = list(model.classes_)
        feature_count = model.n_features_in_
    except Exception:
        return False

    if isinstance(feature_count, bool) or not isinstance(feature_count, Integral):
        return False
    if int(feature_count) != len(features):
        return False
    if len(classes) < 2:
        return False

    try:
        allowed_values = list(allowed_classes)
        if not allowed_values or any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in allowed_values
        ):
            return False
        allowed = {int(value) for value in allowed_values}
        if len(allowed) != len(allowed_values):
            return False

        # sklearn class labels are discrete class identifiers. Equality alone
        # is insufficient here: bools/floats compare equal to integers, and a
        # set comparison would hide duplicate class entries in malformed
        # persisted artifacts.
        if any(
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or int(value) not in allowed
            for value in classes
        ):
            return False
        normalized_classes = [int(value) for value in classes]
        if len(set(normalized_classes)) != len(normalized_classes):
            return False
        if require_all_classes and set(normalized_classes) != allowed:
            return False
    except Exception:
        return False

    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is None:
        return False
    try:
        if list(fitted_names) != features:
            return False
    except Exception:
        return False

    return True
