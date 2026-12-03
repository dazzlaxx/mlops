"""Проверки HTTP-интерфейса.

Сервер не запускается: TestClient вызывает приложение напрямую.
Тесты, которым нужна обученная модель, пропускаются, если её нет.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import Observation, app
from src.predict import MODEL_FILE
from src.schema import RANGES

client = TestClient(app)

needs_model = pytest.mark.skipif(
    not MODEL_FILE.exists(), reason="модель не обучена: сначала dvc repro"
)

RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.98,
    "AveBedrms": 1.02,
    "Population": 322.0,
    "AveOccup": 2.56,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@needs_model
def test_predict_returns_one_number_per_record() -> None:
    poor = dict(RECORD, MedInc=1.5)
    response = client.post("/predict", json={"records": [RECORD, poor]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    assert all(0.0 <= p <= 10.0 for p in predictions)


def test_invalid_latitude_is_rejected() -> None:
    bad = dict(RECORD, Latitude=95.0)
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422


def test_missing_field_is_rejected() -> None:
    incomplete = {k: v for k, v in RECORD.items() if k != "MedInc"}
    response = client.post("/predict", json={"records": [incomplete]})
    assert response.status_code == 422


def test_unknown_field_is_rejected() -> None:
    response = client.post("/predict", json={"records": [dict(RECORD, price=1.0)]})
    assert response.status_code == 422


def test_empty_request_is_rejected() -> None:
    response = client.post("/predict", json={"records": []})
    assert response.status_code == 422


def test_missing_model_gives_503(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("src.api.MODEL_FILE", tmp_path / "absent.joblib")
    response = client.post("/predict", json={"records": [RECORD]})
    assert response.status_code == 503


@pytest.mark.parametrize("name", [c for c in RANGES if c != "MedHouseVal"])
def test_request_bounds_match_schema(name: str) -> None:
    spec = Observation.model_json_schema()["properties"][name]
    low, high = RANGES[name]
    assert (spec["minimum"], spec["maximum"]) == (low, high)
