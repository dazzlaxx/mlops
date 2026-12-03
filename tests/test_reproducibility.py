"""Метрики в Git согласованы с пайплайном; чисел, зашитых вручную, в тесте нет."""

import hashlib
import json
from pathlib import Path

import yaml

METRICS = Path("reports/metrics.json")
LOCK = Path("dvc.lock")
PARAMS = Path("params.yaml")


def load_metrics() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


def test_metrics_file_exists():
    assert METRICS.exists(), "reports/metrics.json нет - сначала dvc repro"


def test_metrics_in_range_and_above_threshold():
    """R2 не ниже порога из params.yaml, остальные метрики осмысленны."""
    metrics = load_metrics()
    min_r2 = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["evaluate"]["min_r2"]
    assert min_r2 <= metrics["r2"] <= 1.0
    assert metrics["mae"] > 0
    assert metrics["rmse"] > 0
    assert metrics["n_test"] > 0


def test_metrics_match_dvc_lock():
    """Файл метрик в Git - ровно тот, что получен последним dvc repro.

    Хеш берётся из dvc.lock, поэтому тест не устаревает при смене данных,
    модели или параметров, но краснеет, если метрики поправили вручную
    или забыли закоммитить обновлённые.
    """
    lock = yaml.safe_load(LOCK.read_text(encoding="utf-8"))
    outs = lock["stages"]["evaluate"]["outs"]
    recorded = next(o["md5"] for o in outs if o["path"] == str(METRICS))
    assert hashlib.md5(METRICS.read_bytes()).hexdigest() == recorded
