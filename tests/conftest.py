"""Shared pytest fixtures using fast session-cached model bundle and isolated DBs."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.ml.trainer import train_and_save_bundle


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train one Scikit-learn bundle per test session so tests execute in milliseconds."""
    model_dir = tmp_path_factory.mktemp("fraud_models")
    train_and_save_bundle(
        model_path=model_dir / "fraud_bundle.joblib",
        metadata_path=model_dir / "metadata.json",
        n_samples=1500,
        seed=42,
        model_version="1.0.0-test",
    )
    return model_dir


def build_test_settings(tmp_path: Path, model_dir: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "log_level": "WARNING",
        "log_format": "console",
        "data_dir": tmp_path,
        "sqlite_db_path": tmp_path / "test_fraud.db",
        "model_dir": model_dir,
        "broker_backend": "memory",
        "training_samples": 1500,
        "alert_cooldown_seconds": 30,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def client(tmp_path: Path, trained_model_dir: Path) -> Iterator[TestClient]:
    settings = build_test_settings(tmp_path, trained_model_dir)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def make_client(tmp_path: Path, trained_model_dir: Path):
    def _factory(
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
        **overrides: Any,
    ) -> TestClient:
        settings = build_test_settings(tmp_path, trained_model_dir, **overrides)
        app = create_app(settings, http_transport=http_transport)
        return TestClient(app)

    return _factory
