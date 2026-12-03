"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/stream/south.csv
    python -m src.predict --input data/stream/south.csv --from-registry champion

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу. Признаки строятся тем же кодом, что и в пайплайне
(src.featurize.build), а порядок колонок берётся у модели.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.featurize import build
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("predict")

MODEL_FILE = Path("models/model.joblib")
ID_COLUMNS = ("Latitude", "Longitude")


def load_local() -> tuple:
    bundle = joblib.load(MODEL_FILE)
    return bundle["model"], bundle["features"]


def load_from_registry(model_name: str, alias: str) -> tuple:
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return model, list(model.feature_names_in_)


def prepare_features(
    frame: pd.DataFrame, params: dict, features: list[str]
) -> pd.DataFrame:
    """Признаки тем же кодом, что в пайплайне, в порядке и составе модели."""
    built = build(
        frame,
        target=params["data"]["target"],
        drop=list(params["data"]["drop"]),
    )
    return built.reindex(columns=features)


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None, help="алиас модели в реестре")
    args = parser.parse_args()

    if args.from_registry:
        model, features = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
        source = f"реестр, алиас {args.from_registry}"
    else:
        model, features = load_local()
        source = str(MODEL_FILE)

    frame = pd.read_csv(args.input)
    x_new = prepare_features(frame, params, features)
    predictions = model.predict(x_new)

    out = frame[[c for c in ID_COLUMNS if c in frame.columns]].copy()
    out["prediction"] = predictions.round(3)
    out.to_csv(ensure_parent(args.output), index=False)
    log.info("модель: %s; предсказано %d строк -> %s", source, len(out), args.output)


if __name__ == "__main__":
    main()
