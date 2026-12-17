"""Typed event, feature, scoring, alert, and API contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
DecisionAction = Literal["APPROVE", "MONITOR", "FLAG_REVIEW", "BLOCK_AND_ALERT"]
AlertStatus = Literal["OPEN", "ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE"]
ChannelType = Literal["pos", "web", "mobile", "atm", "api"]


class TransactionEvent(BaseModel):
    """Inbound financial transaction event consumed from stream or scored via REST."""

    transaction_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    card_id: str = Field(..., min_length=1, max_length=128)
    merchant_id: str = Field(..., min_length=1, max_length=128)
    merchant_category: str = Field(..., min_length=1, max_length=64)
    amount: float = Field(..., gt=0.0, le=10_000_000.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    country: str = Field(..., min_length=2, max_length=2)
    city: str = Field(..., min_length=1, max_length=100)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    device_id: str = Field(..., min_length=1, max_length=128)
    is_new_device: bool = False
    card_present: bool = True
    channel: ChannelType = "pos"
    home_country: str | None = Field(default=None, min_length=2, max_length=2)

    @field_validator("currency", "country", "home_country", mode="before")
    @classmethod
    def _upper_iso(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("timestamp", mode="before")
    @classmethod
    def _ensure_utc(cls, value: object) -> object:
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class EngineeredFeatures(BaseModel):
    """Real-time behavioral, velocity, and geospatial features computed per transaction."""

    amount_log: float
    amount_to_user_avg_ratio: float
    amount_zscore: float
    tx_count_1m: int
    tx_count_1h: int
    amount_sum_1h: float
    time_since_last_tx_sec: float
    distinct_merchants_1h: int
    distinct_countries_1h: int
    travel_speed_kmh: float
    distance_from_prev_km: float
    is_foreign_country: int
    is_high_risk_mcc: int
    is_night_hour: int
    is_new_device: int
    card_not_present: int


class FeatureContribution(BaseModel):
    """Per-feature driver explaining why a transaction received its risk score."""

    feature: str
    value: float
    contribution: float
    reason_code: str


class ScoringResult(BaseModel):
    """Real-time fraud + anomaly scoring outcome."""

    transaction_id: str
    user_id: str
    card_id: str
    amount: float
    currency: str
    merchant_category: str
    country: str
    timestamp: datetime
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    decision: DecisionAction
    triggered_rules: list[str] = Field(default_factory=list)
    top_drivers: list[FeatureContribution] = Field(default_factory=list)
    features: EngineeredFeatures
    alert_id: str | None = None
    alert_dispatched: bool = False
    model_version: str
    scoring_latency_ms: float


class BatchScoreRequest(BaseModel):
    transactions: list[TransactionEvent] = Field(..., min_length=1, max_length=250)


class BatchScoreResponse(BaseModel):
    total: int
    flagged_count: int
    results: list[ScoringResult]


class StreamPublishResponse(BaseModel):
    status: Literal["queued"] = "queued"
    topic: str
    transaction_id: str
    broker_backend: str


class AlertRecord(BaseModel):
    """Persisted fraud alert with delivery status and investigation workflow state."""

    alert_id: str
    transaction_id: str
    user_id: str
    card_id: str
    risk_score: float
    risk_level: RiskLevel
    decision: DecisionAction
    reason_codes: list[str]
    summary: str
    status: AlertStatus = "OPEN"
    suppressed_duplicates: int = 0
    webhook_delivered: bool = False
    webhook_attempts: int = 0
    transaction_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class AlertListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    alerts: list[AlertRecord]


class AlertStatusUpdateRequest(BaseModel):
    status: AlertStatus


class SimulatorStartRequest(BaseModel):
    transactions_per_sec: float = Field(default=5.0, ge=0.5, le=200.0)
    fraud_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    max_transactions: int | None = Field(default=None, ge=1, le=50000)


class SimulatorStatusResponse(BaseModel):
    running: bool
    broker_backend: str
    published_count: int
    fraud_injected_count: int
    transactions_per_sec: float
    fraud_rate: float


class ModelEvaluationMetrics(BaseModel):
    model_version: str
    trained_at: datetime
    training_samples: int
    fraud_rate: float
    roc_auc: float
    pr_auc: float
    f1_at_0_5: float
    precision_at_0_5: float
    recall_at_0_5: float
    anomaly_roc_auc: float
    feature_names: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    model_loaded: bool
    broker_ready: bool
    database_ok: bool
    consumer_running: bool
    broker_backend: str
    model_version: str
    open_alerts: int


class ErrorResponse(BaseModel):
    correlation_id: str
    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
