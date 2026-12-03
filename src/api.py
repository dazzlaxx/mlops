"""HTTP-интерфейс к модели: минимальный сервис на FastAPI.

Запуск локально или в Colab:  uvicorn src.api:app --port 8000
В лабораторной работе сервис не разворачивается в интернете: его поведение
проверяется тестами через TestClient, которому отдельный сервер не нужен.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import MODEL_FILE, load_local, prepare_features
from src.utils import load_params

app = FastAPI(title="California Housing - прогноз стоимости жилья", version="1.0")


class Observation(BaseModel):
    """Один район в том виде, в каком приходят исходные данные (без цены).

    Границы совпадают со схемой данных (src.schema.RANGES): это проверяет тест.
    """

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(ge=0.0, le=20.0)
    HouseAge: float = Field(ge=0.0, le=100.0)
    AveRooms: float = Field(ge=0.0, le=200.0)
    AveBedrms: float = Field(ge=0.0, le=50.0)
    Population: float = Field(ge=0.0, le=50_000.0)
    AveOccup: float = Field(ge=0.0, le=2_000.0)
    Latitude: float = Field(ge=32.0, le=42.5)
    Longitude: float = Field(ge=-125.0, le=-114.0)


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[float]
    model_version: str


@lru_cache(maxsize=1)
def get_model() -> tuple:
    return load_local()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if not MODEL_FILE.exists():
        raise HTTPException(status_code=503, detail="модель не обучена: dvc repro")
    model, features = get_model()

    frame = pd.DataFrame([r.model_dump() for r in request.records])
    x_new = prepare_features(frame, load_params(), features)
    predictions = model.predict(x_new)
    return PredictResponse(
        predictions=[round(float(p), 3) for p in predictions],
        model_version=str(MODEL_FILE),
    )
