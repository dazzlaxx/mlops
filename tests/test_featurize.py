"""Проверки подготовки признаков и разбиения данных."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.featurize import build
from src.prepare import split


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MedInc": [3.0, 5.0, 2.0, 8.0],
            "HouseAge": [10.0, 20.0, 30.0, 40.0],
            "AveRooms": [6.0, 5.0, 4.0, 7.0],
            "AveOccup": [3.0, 2.5, 0.0, 2.0],
            "Latitude": [37.0, 38.0, 36.0, 40.0],
            "MedHouseVal": [2.0, 3.0, 1.5, 4.5],
        }
    )


def test_target_is_last_and_not_a_feature() -> None:
    built = build(sample_frame(), target="MedHouseVal", drop=[])
    assert built.columns[-1] == "MedHouseVal"
    assert "MedHouseVal" not in built.columns[:-1]


def test_inference_frame_has_no_target() -> None:
    new_data = sample_frame().drop(columns=["MedHouseVal"])
    built = build(new_data, target="MedHouseVal", drop=[])
    assert "MedHouseVal" not in built.columns
    assert "rooms_per_person" in built.columns


def test_columns_from_drop_are_removed() -> None:
    built = build(sample_frame(), target="MedHouseVal", drop=["HouseAge"])
    assert "HouseAge" not in built.columns
    assert "MedInc" in built.columns


def test_rooms_per_person_is_finite() -> None:
    built = build(sample_frame(), target="MedHouseVal", drop=[])
    assert built.loc[0, "rooms_per_person"] == pytest.approx(3.0)
    # AveOccup = 0 не даёт деления на ноль: знаменатель ограничен снизу единицей
    assert built.loc[2, "rooms_per_person"] == pytest.approx(4.0)
    assert np.isfinite(built["rooms_per_person"]).all()


def test_split_sizes_and_no_overlap() -> None:
    frame = pd.DataFrame({"row_id": range(100), "x": np.arange(100.0)})
    train, test = split(frame, test_size=0.2, seed=42)
    assert (len(train), len(test)) == (80, 20)
    assert set(train["row_id"]).isdisjoint(test["row_id"])
    assert set(train["row_id"]) | set(test["row_id"]) == set(range(100))


def test_split_is_reproducible_and_depends_on_seed() -> None:
    frame = pd.DataFrame({"row_id": range(100)})
    first, _ = split(frame, test_size=0.2, seed=42)
    again, _ = split(frame, test_size=0.2, seed=42)
    other, _ = split(frame, test_size=0.2, seed=7)
    assert first.equals(again)
    assert not first.equals(other)
