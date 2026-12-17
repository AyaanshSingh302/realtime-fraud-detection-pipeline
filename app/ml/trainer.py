"""Scikit-learn hybrid fraud & anomaly model trainer and artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import FEATURE_NAMES
from app.models.schemas import ModelEvaluationMetrics

logger = logging.getLogger(__name__)


def generate_synthetic_dataset(
    n_samples: int = 8000,
    *,
    fraud_rate: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic labeled financial feature vectors across normal and 4 fraud archetypes."""
    rng = np.random.default_rng(seed)
    n_fraud = max(40, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    # --- Legitimate transactions (including legitimate high-spend & normal international travel) ---
    n_biz = max(20, int(n_legit * 0.06))
    n_std = n_legit - n_biz

    legit_amount = rng.lognormal(mean=3.8, sigma=0.75, size=n_std).clip(2.0, 1400.0)
    legit_avg_ratio = rng.lognormal(mean=0.0, sigma=0.35, size=n_std).clip(0.2, 2.8)
    legit_zscore = ((legit_avg_ratio - 1.0) * 1.8 + rng.normal(0.0, 0.4, size=n_std)).clip(-2.5, 2.8)
    legit_tx_1m = rng.choice([1, 2, 3], size=n_std, p=[0.88, 0.10, 0.02]).astype(float)
    legit_tx_1h = (legit_tx_1m + rng.poisson(0.7, size=n_std)).clip(1, 7).astype(float)
    legit_sum_1h = legit_amount * rng.uniform(1.0, 2.1, size=n_std)
    legit_elapsed = rng.exponential(scale=1600.0, size=n_std).clip(35.0, 86400.0)
    legit_merch_1h = rng.choice([1, 2, 3], size=n_std, p=[0.78, 0.19, 0.03]).astype(float)
    legit_countries_1h = np.ones(n_std, dtype=float)
    legit_dist = rng.exponential(scale=6.0, size=n_std).clip(0.0, 45.0)
    legit_speed = (legit_dist / np.maximum(legit_elapsed / 3600.0, 0.25)).clip(0.0, 140.0)
    legit_foreign = rng.binomial(1, 0.03, size=n_std).astype(float)
    legit_high_mcc = rng.binomial(1, 0.05, size=n_std).astype(float)
    legit_night = rng.binomial(1, 0.08, size=n_std).astype(float)
    legit_new_dev = rng.binomial(1, 0.04, size=n_std).astype(float)
    legit_cnp = rng.binomial(1, 0.28, size=n_std).astype(float)

    X_legit_std = np.column_stack(
        [
            np.log1p(legit_amount),
            legit_avg_ratio,
            legit_zscore,
            legit_tx_1m,
            legit_tx_1h,
            legit_sum_1h,
            legit_elapsed,
            legit_merch_1h,
            legit_countries_1h,
            legit_speed,
            legit_dist,
            legit_foreign,
            legit_high_mcc,
            legit_night,
            legit_new_dev,
            legit_cnp,
        ]
    )

    # Legitimate international/high-spend business travelers (known device, physical flight speed < 850 km/h)
    biz_amt = rng.uniform(300.0, 2600.0, size=n_biz)
    biz_dist = rng.uniform(400.0, 5500.0, size=n_biz)
    biz_elapsed = rng.uniform(14400.0, 43200.0, size=n_biz)
    X_legit_biz = np.column_stack(
        [
            np.log1p(biz_amt),
            rng.uniform(1.5, 4.8, size=n_biz),
            rng.uniform(0.5, 3.2, size=n_biz),
            rng.choice([1.0, 2.0], size=n_biz),
            rng.integers(1, 4, size=n_biz).astype(float),
            biz_amt * rng.uniform(1.0, 1.8, size=n_biz),
            biz_elapsed,
            rng.choice([1.0, 2.0], size=n_biz),
            rng.choice([1.0, 2.0], size=n_biz),
            (biz_dist / (biz_elapsed / 3600.0)).clip(0.0, 820.0),
            biz_dist,
            np.ones(n_biz),
            rng.binomial(1, 0.20, size=n_biz).astype(float),
            rng.binomial(1, 0.25, size=n_biz).astype(float),
            np.zeros(n_biz),
            rng.binomial(1, 0.45, size=n_biz).astype(float),
        ]
    )
    X_legit = np.vstack([X_legit_std, X_legit_biz])

    # --- Fraud Archetypes ---
    per_type = n_fraud // 4
    rem = n_fraud - (per_type * 3)
    counts = [per_type, per_type, per_type, rem]
    fraud_blocks: list[np.ndarray] = []

    # 1) Card-testing burst
    c = counts[0]
    amt1 = rng.uniform(1.0, 22.0, size=c)
    tx1m = rng.integers(5, 16, size=c).astype(float)
    tx1h = tx1m + rng.integers(2, 12, size=c).astype(float)
    fraud_blocks.append(
        np.column_stack(
            [
                np.log1p(amt1),
                rng.uniform(0.05, 0.45, size=c),
                rng.uniform(-1.5, 0.3, size=c),
                tx1m,
                tx1h,
                amt1 * tx1h,
                rng.uniform(1.0, 14.0, size=c),
                rng.integers(3, 9, size=c).astype(float),
                np.ones(c),
                rng.uniform(0.0, 30.0, size=c),
                rng.uniform(0.0, 8.0, size=c),
                rng.binomial(1, 0.35, size=c).astype(float),
                rng.binomial(1, 0.40, size=c).astype(float),
                rng.binomial(1, 0.45, size=c).astype(float),
                rng.binomial(1, 0.65, size=c).astype(float),
                np.ones(c),
            ]
        )
    )

    # 2) Impossible geo-travel
    c = counts[1]
    amt2 = rng.uniform(180.0, 2600.0, size=c)
    dist2 = rng.uniform(1400.0, 12000.0, size=c)
    elapsed2 = rng.uniform(45.0, 900.0, size=c)
    speed2 = dist2 / (elapsed2 / 3600.0)
    fraud_blocks.append(
        np.column_stack(
            [
                np.log1p(amt2),
                rng.uniform(2.5, 12.0, size=c),
                rng.uniform(1.8, 7.5, size=c),
                rng.choice([2.0, 3.0], size=c),
                rng.integers(2, 6, size=c).astype(float),
                amt2 * rng.uniform(1.2, 2.5, size=c),
                elapsed2,
                rng.integers(2, 4, size=c).astype(float),
                rng.integers(2, 4, size=c).astype(float),
                speed2,
                dist2,
                np.ones(c),
                rng.binomial(1, 0.55, size=c).astype(float),
                rng.binomial(1, 0.45, size=c).astype(float),
                rng.binomial(1, 0.70, size=c).astype(float),
                rng.binomial(1, 0.75, size=c).astype(float),
            ]
        )
    )

    # 3) Account takeover high-value drain (crypto/wire/luxury)
    c = counts[2]
    amt3 = rng.uniform(1200.0, 9500.0, size=c)
    ratio3 = rng.uniform(5.5, 30.0, size=c)
    fraud_blocks.append(
        np.column_stack(
            [
                np.log1p(amt3),
                ratio3,
                rng.uniform(3.2, 12.0, size=c),
                rng.choice([1.0, 2.0, 3.0], size=c),
                rng.integers(2, 6, size=c).astype(float),
                amt3 * rng.uniform(1.0, 2.2, size=c),
                rng.uniform(15.0, 400.0, size=c),
                rng.integers(1, 4, size=c).astype(float),
                rng.choice([1.0, 2.0], size=c),
                rng.uniform(0.0, 180.0, size=c),
                rng.uniform(0.0, 90.0, size=c),
                rng.binomial(1, 0.75, size=c).astype(float),
                np.ones(c),
                rng.binomial(1, 0.70, size=c).astype(float),
                np.ones(c),
                np.ones(c),
            ]
        )
    )

    # 4) Stealth / borderline multi-signal fraud
    c = counts[3]
    amt4 = rng.uniform(250.0, 2200.0, size=c)
    fraud_blocks.append(
        np.column_stack(
            [
                np.log1p(amt4),
                rng.uniform(2.8, 8.0, size=c),
                rng.uniform(1.8, 5.0, size=c),
                rng.choice([2.0, 3.0, 4.0], size=c),
                rng.integers(3, 8, size=c).astype(float),
                amt4 * rng.uniform(1.5, 3.5, size=c),
                rng.uniform(20.0, 300.0, size=c),
                rng.integers(2, 5, size=c).astype(float),
                rng.choice([1.0, 2.0], size=c),
                rng.uniform(0.0, 450.0, size=c),
                rng.uniform(0.0, 350.0, size=c),
                np.ones(c),
                rng.binomial(1, 0.65, size=c).astype(float),
                rng.binomial(1, 0.65, size=c).astype(float),
                np.ones(c),
                np.ones(c),
            ]
        )
    )

    X_fraud = np.vstack(fraud_blocks)
    X = np.vstack([X_legit, X_fraud])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def raw_anomaly_to_prob(raw_scores: np.ndarray, low_bound: float, high_bound: float) -> np.ndarray:
    """Map IsolationForest decision_function scores (higher = more normal) into [0, 1] anomaly risk."""
    span = max(1e-6, high_bound - low_bound)
    normalized = (high_bound - raw_scores) / span
    return np.clip(normalized, 0.0, 1.0)


def train_and_save_bundle(
    *,
    model_path: Path,
    metadata_path: Path,
    n_samples: int = 8000,
    seed: int = 42,
    model_version: str = "1.0.0",
) -> dict[str, Any]:
    """Train supervised GBDT + unsupervised IsolationForest models and persist artifacts."""
    X, y = generate_synthetic_dataset(n_samples=n_samples, fraud_rate=0.08, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=seed,
    )

    supervised_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.08,
                    max_depth=6,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    supervised_model.fit(X_train, y_train)

    # Unsupervised anomaly detector trained strictly on legitimate baseline distribution
    X_legit_train = X_train[y_train == 0]
    anomaly_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.06,
                    random_state=seed,
                ),
            ),
        ]
    )
    anomaly_model.fit(X_legit_train)

    legit_decision_scores = anomaly_model.decision_function(X_legit_train)
    # Calibrate bounds so normal transactions sit near ~0.10-0.35 and outliers approach ~0.85-1.0
    anomaly_low = float(np.percentile(legit_decision_scores, 1)) - 0.14
    anomaly_high = float(np.percentile(legit_decision_scores, 95))

    y_prob = supervised_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    raw_anom = anomaly_model.decision_function(X_test)
    anom_prob = raw_anomaly_to_prob(raw_anom, anomaly_low, anomaly_high)

    perm_imp = permutation_importance(
        supervised_model,
        X_test,
        y_test,
        n_repeats=4,
        random_state=seed,
    )
    raw_imp = np.maximum(0.0, perm_imp.importances_mean)
    if float(raw_imp.sum()) > 0:
        norm_imp = raw_imp / float(raw_imp.sum())
    else:
        norm_imp = np.full(len(FEATURE_NAMES), 1.0 / len(FEATURE_NAMES))

    metrics = ModelEvaluationMetrics(
        model_version=model_version,
        trained_at=datetime.now(UTC),
        training_samples=len(y_train),
        fraud_rate=round(float(y.mean()), 4),
        roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
        pr_auc=round(float(average_precision_score(y_test, y_prob)), 4),
        f1_at_0_5=round(float(f1_score(y_test, y_pred)), 4),
        precision_at_0_5=round(float(precision_score(y_test, y_pred)), 4),
        recall_at_0_5=round(float(recall_score(y_test, y_pred)), 4),
        anomaly_roc_auc=round(float(roc_auc_score(y_test, anom_prob)), 4),
        feature_names=list(FEATURE_NAMES),
    )

    bundle: dict[str, Any] = {
        "model_version": model_version,
        "supervised_model": supervised_model,
        "anomaly_model": anomaly_model,
        "anomaly_low": anomaly_low,
        "anomaly_high": anomaly_high,
        "feature_names": list(FEATURE_NAMES),
        "feature_means": np.mean(X_legit_train, axis=0).tolist(),
        "feature_stds": np.maximum(1e-5, np.std(X_legit_train, axis=0)).tolist(),
        "feature_importances": norm_imp.tolist(),
        "metrics": metrics.model_dump(mode="json"),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    metadata_path.write_text(json.dumps(metrics.model_dump(mode="json"), indent=2), encoding="utf-8")
    logger.info(
        "Trained and persisted fraud + anomaly model bundle",
        extra={
            "model_path": str(model_path),
            "roc_auc": metrics.roc_auc,
            "pr_auc": metrics.pr_auc,
            "anomaly_roc_auc": metrics.anomaly_roc_auc,
        },
    )
    return bundle
