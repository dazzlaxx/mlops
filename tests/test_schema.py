"""Проверки схемы исходных данных."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw, violations


def good_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MedInc": [8.3252, 7.2574],
            "HouseAge": [41.0, 21.0],
            "AveRooms": [6.98, 6.24],
            "AveBedrms": [1.02, 0.97],
            "Population": [322.0, 2401.0],
            "AveOccup": [2.56, 2.11],
            "Latitude": [37.88, 37.86],
            "Longitude": [-122.23, -122.22],
            "MedHouseVal": [4.526, 3.585],
        }
    )


def test_valid_frame_passes() -> None:
    assert len(validate_raw(good_frame())) == 2


def test_extra_column_is_allowed() -> None:
    frame = good_frame().assign(comment=["a", "b"])
    assert "comment" in validate_raw(frame).columns


def test_integer_values_are_coerced_to_float() -> None:
    frame = good_frame().astype({"HouseAge": int})
    assert str(validate_raw(frame)["HouseAge"].dtype) == "float64"


def test_latitude_out_of_range_is_rejected() -> None:
    frame = good_frame()
    frame.loc[0, "Latitude"] = 91.0
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_negative_target_is_rejected() -> None:
    frame = good_frame()
    frame.loc[1, "MedHouseVal"] = -5.0
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_missing_value_is_rejected() -> None:
    frame = good_frame()
    frame.loc[0, "MedInc"] = float("nan")
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_missing_column_is_rejected() -> None:
    with pytest.raises(SchemaErrors):
        validate_raw(good_frame().drop(columns=["Latitude"]))


def test_all_violations_are_collected() -> None:
    frame = good_frame()
    frame.loc[0, "MedInc"] = -3.0
    frame.loc[1, "Latitude"] = 91.0
    report = violations(frame)
    assert len(report) == 2
    assert set(report["column"]) == {"MedInc", "Latitude"}
