"""Real-time hybrid Scikit-learn fraud & anomaly scorer with explainable risk drivers."""

from __future__ import annotations

import logging
import time
from threading import RLock
from typing import Any

import joblib
import numpy as np

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError
from app.ml.features import (
    FEATURE_NAMES,
    REASON_CODE_BY_FEATURE,
    VelocityFeatureStore,
    features_to_array,
)
from app.ml.trainer import raw_anomaly_to_prob, train_and_save_bundle
from app.models.schemas import (
    DecisionAction,
    EngineeredFeatures,
    FeatureContribution,
    ModelEvaluationMetrics,
    RiskLevel,
    ScoringResult,
    TransactionEvent,
)

logger = logging.getLogger(__name__)


class FraudScorer:
    """Thread-safe real-time scorer combining HistGradientBoosting, IsolationForest, and rules."""

    def __init__(self, settings: Settings, feature_store: VelocityFeatureStore) -> None:
        self._settings = settings
        self._feature_store = feature_store
        self._lock = RLock()
        self._bundle: dict[str, Any] = self._load_or_train()

    def _load_or_train(self) -> dict[str, Any]:
        if self._settings.model_path.exists():
            logger.info("Loading fraud model bundle", extra={"path": str(self._settings.model_path)})
            return dict(joblib.load(self._settings.model_path))

        if not self._settings.auto_train_if_missing:
            raise ModelUnavailableError(
                f"Model bundle not found at '{self._settings.model_path}' and AUTO_TRAIN_IF_MISSING=false."
            )

        return train_and_save_bundle(
            model_path=self._settings.model_path,
            metadata_path=self._settings.metadata_path,
            n_samples=self._settings.training_samples,
            seed=self._settings.random_seed,
            model_version=self._settings.app_version,
        )

    def retrain(self, *, n_samples: int | None = None) -> ModelEvaluationMetrics:
        with self._lock:
            self._bundle = train_and_save_bundle(
                model_path=self._settings.model_path,
                metadata_path=self._settings.metadata_path,
                n_samples=n_samples or self._settings.training_samples,
                seed=self._settings.random_seed,
                model_version=self._settings.app_version,
            )
            return self.get_metrics()

    def get_metrics(self) -> ModelEvaluationMetrics:
        return ModelEvaluationMetrics(**self._bundle["metrics"])

    @property
    def model_version(self) -> str:
        return str(self._bundle["model_version"])

    def _evaluate_guardrail_rules(
        self,
        tx: TransactionEvent,
        features: EngineeredFeatures,
        anomaly_score: float,
    ) -> tuple[list[str], float]:
        rules: list[str] = []
        floor_score = 0.0

        if (
            features.travel_speed_kmh >= self._settings.impossible_travel_kmh
            and features.distance_from_prev_km >= 100.0
        ):
            rules.append("IMPOSSIBLE_TRAVEL_VELOCITY")
            floor_score = max(floor_score, self._settings.critical_risk_threshold + 0.04)

        if features.tx_count_1m >= self._settings.velocity_burst_count_1m:
            rules.append("RAPID_CARD_TESTING_BURST")
            floor_score = max(floor_score, self._settings.high_risk_threshold + 0.08)

        if features.amount_to_user_avg_ratio >= 8.0 and tx.amount >= 500.0:
            rules.append("EXTREME_AMOUNT_SPIKE")
            floor_score = max(floor_score, self._settings.high_risk_threshold + 0.05)

        if (
            features.is_new_device == 1
            and features.is_foreign_country == 1
            and features.is_high_risk_mcc == 1
        ):
            rules.append("NEW_DEVICE_FOREIGN_HIGH_RISK_MCC")
            floor_score = max(floor_score, self._settings.high_risk_threshold + 0.06)

        if anomaly_score >= 0.80:
            rules.append("HIGH_ISOLATION_ANOMALY")
            floor_score = max(floor_score, self._settings.high_risk_threshold)

        return rules, min(0.99, floor_score)

    def _explain_top_drivers(self, X: np.ndarray, *, top_n: int = 4) -> list[FeatureContribution]:
        means = np.asarray(self._bundle["feature_means"], dtype=np.float64)
        stds = np.asarray(self._bundle["feature_stds"], dtype=np.float64)
        importances = np.asarray(self._bundle["feature_importances"], dtype=np.float64)

        row = X[0]
        # Positive deviation relative to benign baseline weighted by learned feature importance
        z_devs = (row - means) / stds
        # time_since_last_tx_sec is risky when unusually SMALL
        time_idx = FEATURE_NAMES.index("time_since_last_tx_sec")
        z_devs[time_idx] = max(0.0, (means[time_idx] - row[time_idx]) / stds[time_idx])

        positive_devs = np.maximum(0.0, z_devs)
        contributions = positive_devs * (importances + 0.02)

        ranked_indices = np.argsort(contributions)[::-1]
        drivers: list[FeatureContribution] = []
        for idx in ranked_indices:
            if contributions[idx] <= 0.05 and len(drivers) >= 1:
                break
            fname = FEATURE_NAMES[int(idx)]
            drivers.append(
                FeatureContribution(
                    feature=fname,
                    value=round(float(row[int(idx)]), 4),
                    contribution=round(float(contributions[int(idx)]), 4),
                    reason_code=REASON_CODE_BY_FEATURE.get(fname, fname.upper()),
                )
            )
            if len(drivers) >= top_n:
                break
        return drivers

    def _map_decision(self, risk_score: float) -> tuple[RiskLevel, DecisionAction]:
        if risk_score >= self._settings.critical_risk_threshold:
            return "CRITICAL", "BLOCK_AND_ALERT"
        if risk_score >= self._settings.high_risk_threshold:
            return "HIGH", "FLAG_REVIEW"
        if risk_score >= self._settings.monitor_risk_threshold:
            return "MEDIUM", "MONITOR"
        return "LOW", "APPROVE"

    def score_transaction(
        self,
        tx: TransactionEvent,
        *,
        record_history: bool = True,
    ) -> ScoringResult:
        started = time.perf_counter()
        features = self._feature_store.extract_features(tx, record_history=record_history)
        X = features_to_array(features)

        with self._lock:
            supervised = self._bundle["supervised_model"]
            anomaly_model = self._bundle["anomaly_model"]
            anom_low = float(self._bundle["anomaly_low"])
            anom_high = float(self._bundle["anomaly_high"])
            model_ver = str(self._bundle["model_version"])

            fraud_prob = float(supervised.predict_proba(X)[0, 1])
            raw_anom = anomaly_model.decision_function(X)
            anomaly_score = float(raw_anomaly_to_prob(raw_anom, anom_low, anom_high)[0])
            drivers = self._explain_top_drivers(X)

        w_sup = self._settings.supervised_weight
        w_anom = self._settings.anomaly_weight
        blended = (w_sup * fraud_prob + w_anom * anomaly_score) / (w_sup + w_anom)

        triggered_rules, floor_score = self._evaluate_guardrail_rules(tx, features, anomaly_score)
        risk_score = round(max(0.0, min(0.9999, max(blended, floor_score))), 4)
        risk_level, decision = self._map_decision(risk_score)

        if record_history and decision == "APPROVE":
            self._feature_store.update_user_baseline(tx)

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        return ScoringResult(
            transaction_id=tx.transaction_id,
            user_id=tx.user_id,
            card_id=tx.card_id,
            amount=tx.amount,
            currency=tx.currency,
            merchant_category=tx.merchant_category,
            country=tx.country,
            timestamp=tx.timestamp,
            fraud_probability=round(fraud_prob, 4),
            anomaly_score=round(anomaly_score, 4),
            risk_score=risk_score,
            risk_level=risk_level,
            decision=decision,
            triggered_rules=triggered_rules,
            top_drivers=drivers,
            features=features,
            model_version=model_ver,
            scoring_latency_ms=latency_ms,
        )
