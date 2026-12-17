"""Typed application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_str_list(value: object) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip() for part in raw.split(",") if part.strip()]
    raise ValueError(f"Cannot parse string list from {type(value).__name__}")


class Settings(BaseSettings):
    """Runtime settings for the Real-Time Fraud & Anomaly Detection Pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "realtime-fraud-detection-pipeline"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = "1.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    api_keys: list[str] = Field(default_factory=list)

    # Storage & ML Artifacts
    data_dir: Path = Path("./data")
    sqlite_db_path: Path = Path("./data/fraud_pipeline.db")
    model_dir: Path = Path("./models")
    model_filename: str = "fraud_bundle.joblib"
    auto_train_if_missing: bool = True
    training_samples: int = Field(default=8000, ge=500, le=100000)
    random_seed: int = 42

    # Streaming Broker
    broker_backend: Literal["memory", "kafka"] = "memory"
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_consumer_group: str = "fraud-scoring-workers"
    kafka_raw_topic: str = "transactions.raw"
    kafka_scored_topic: str = "transactions.scored"
    kafka_alert_topic: str = "alerts.fraud"
    kafka_dlq_topic: str = "transactions.dlq"
    stream_consumer_enabled: bool = True

    # Real-Time Feature Store & Risk Thresholds
    feature_window_seconds: int = Field(default=3600, ge=60, le=86400)
    burst_window_seconds: int = Field(default=60, ge=10, le=600)
    monitor_risk_threshold: float = Field(default=0.45, ge=0.05, le=0.95)
    high_risk_threshold: float = Field(default=0.70, ge=0.10, le=0.98)
    critical_risk_threshold: float = Field(default=0.85, ge=0.20, le=0.99)
    supervised_weight: float = Field(default=0.70, ge=0.0, le=1.0)
    anomaly_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    impossible_travel_kmh: float = Field(default=900.0, ge=200.0, le=5000.0)
    velocity_burst_count_1m: int = Field(default=5, ge=2, le=50)

    # Automated Alerting & Webhooks
    alert_cooldown_seconds: int = Field(default=30, ge=0, le=3600)
    alert_webhook_urls: list[str] = Field(default_factory=list)
    alert_webhook_secret: str = "dev-webhook-hmac-secret"
    alert_webhook_timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    alert_webhook_max_retries: int = Field(default=2, ge=0, le=5)

    # Simulator Defaults
    simulator_default_tps: float = Field(default=5.0, ge=0.2, le=200.0)
    simulator_default_fraud_rate: float = Field(default=0.12, ge=0.0, le=1.0)

    @field_validator("cors_origins", "api_keys", "alert_webhook_urls", mode="before")
    @classmethod
    def _validate_lists(cls, value: object) -> list[str]:
        return _parse_str_list(value)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Settings:
        if not (self.monitor_risk_threshold < self.high_risk_threshold < self.critical_risk_threshold):
            raise ValueError(
                "Thresholds must satisfy monitor_risk_threshold < high_risk_threshold < critical_risk_threshold."
            )
        weight_sum = self.supervised_weight + self.anomaly_weight
        if weight_sum <= 0.0:
            raise ValueError("supervised_weight + anomaly_weight must be > 0.")
        return self

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_filename

    @property
    def metadata_path(self) -> Path:
        return self.model_dir / "metadata.json"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if str(self.sqlite_db_path) != ":memory:":
            self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
