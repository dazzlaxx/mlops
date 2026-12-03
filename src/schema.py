"""Схема исходных данных California Housing. Проверка выполняется до любой обработки.

Pandera описывает ожидания от таблицы декларативно: типы, диапазоны,
обязательность. Нарушение схемы - это ошибка данных, а не кода, и она должна
обнаруживаться на входе пайплайна, а не в метрике на выходе.
"""

from __future__ import annotations

import pandas as pd
import pandera as pa
from pandera.errors import SchemaErrors

# Допустимые границы с запасом над реальными значениями набора.
# Цена MedHouseVal - в единицах 100 000 USD, в наборе она ограничена сверху ~5.
RANGES: dict[str, tuple[float, float]] = {
    "MedInc": (0.0, 20.0),
    "HouseAge": (0.0, 100.0),
    "AveRooms": (0.0, 200.0),
    "AveBedrms": (0.0, 50.0),
    "Population": (0.0, 50_000.0),
    "AveOccup": (0.0, 2_000.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-125.0, -114.0),
    "MedHouseVal": (0.0, 6.0),
}

RAW_SCHEMA = pa.DataFrameSchema(
    {
        name: pa.Column(float, pa.Check.in_range(low, high), nullable=False)
        for name, (low, high) in RANGES.items()
    },
    strict=False,  # лишние колонки допустимы
    coerce=True,  # типы приводятся, если это возможно без потерь
    name="raw_housing",
)

REPORT_COLUMNS = [
    "schema_context",
    "column",
    "check",
    "check_number",
    "failure_case",
    "index",
]


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Проверяет таблицу целиком и собирает все нарушения, а не первое."""
    return RAW_SCHEMA.validate(frame, lazy=True)


def violations(frame: pd.DataFrame) -> pd.DataFrame:
    """Таблица нарушений: колонка, проверка, значение, строка. Пустая, если их нет."""
    try:
        RAW_SCHEMA.validate(frame, lazy=True)
    except SchemaErrors as err:
        return err.failure_cases
    return pd.DataFrame(columns=REPORT_COLUMNS)
