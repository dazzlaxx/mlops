"""Проверки подготовки данных для предсказания."""

from __future__ import annotations

import pandas as pd
import pytest

from src.predict import prepare_features

PARAMS = {"data": {"target": "MedHouseVal", "drop": []}}

# Порядок намеренно не совпадает с порядком колонок во входных данных.
FEATURES = ["rooms_per_person", "AveOccup", "MedInc", "HouseAge", "AveRooms"]


def raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MedInc": [3.0, 5.0],
            "HouseAge": [10.0, 20.0],
            "AveRooms": [6.0, 5.0],
            "AveOccup": [3.0, 2.5],
            "Latitude": [37.0, 38.0],
            "MedHouseVal": [2.0, 3.0],
        }
    )


def test_columns_match_model_order() -> None:
    prepared = prepare_features(raw_frame(), PARAMS, FEATURES)
    assert list(prepared.columns) == FEATURES


def test_missing_feature_becomes_empty_column() -> None:
    prepared = prepare_features(raw_frame(), PARAMS, [*FEATURES, "Population"])
    assert prepared["Population"].isna().all()


def test_target_and_unknown_columns_are_dropped() -> None:
    prepared = prepare_features(raw_frame(), PARAMS, FEATURES)
    assert "MedHouseVal" not in prepared.columns
    assert "Latitude" not in prepared.columns


def test_derived_feature_uses_pipeline_formula() -> None:
    prepared = prepare_features(raw_frame(), PARAMS, FEATURES)
    expected = [6.0 / 3.0, 5.0 / 2.5]
    assert prepared["rooms_per_person"].tolist() == pytest.approx(expected)
