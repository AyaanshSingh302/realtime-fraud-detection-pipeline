"""Stateful sliding-window velocity, geospatial, and behavioral feature engineering."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

import numpy as np

from app.models.schemas import EngineeredFeatures, TransactionEvent

FEATURE_NAMES: tuple[str, ...] = (
    "amount_log",
    "amount_to_user_avg_ratio",
    "amount_zscore",
    "tx_count_1m",
    "tx_count_1h",
    "amount_sum_1h",
    "time_since_last_tx_sec",
    "distinct_merchants_1h",
    "distinct_countries_1h",
    "travel_speed_kmh",
    "distance_from_prev_km",
    "is_foreign_country",
    "is_high_risk_mcc",
    "is_night_hour",
    "is_new_device",
    "card_not_present",
)

HIGH_RISK_MCCS: frozenset[str] = frozenset(
    {"crypto_exchange", "wire_transfer", "luxury_retail", "gaming", "gambling"}
)

REASON_CODE_BY_FEATURE: dict[str, str] = {
    "amount_log": "HIGH_TRANSACTION_AMOUNT",
    "amount_to_user_avg_ratio": "AMOUNT_SPIKE_OVER_BASELINE",
    "amount_zscore": "STATISTICAL_AMOUNT_OUTLIER",
    "tx_count_1m": "RAPID_1M_VELOCITY_BURST",
    "tx_count_1h": "ELEVATED_1H_FREQUENCY",
    "amount_sum_1h": "HIGH_HOURLY_CUMULATIVE_SPEND",
    "time_since_last_tx_sec": "RAPID_SUBSEQUENT_ATTEMPT",
    "distinct_merchants_1h": "MULTI_MERCHANT_CARD_TESTING",
    "distinct_countries_1h": "MULTI_COUNTRY_ACTIVITY",
    "travel_speed_kmh": "IMPOSSIBLE_TRAVEL_VELOCITY",
    "distance_from_prev_km": "LARGE_GEOGRAPHIC_JUMP",
    "is_foreign_country": "CROSS_BORDER_TRANSACTION",
    "is_high_risk_mcc": "HIGH_RISK_MERCHANT_CATEGORY",
    "is_night_hour": "OFF_HOURS_ACTIVITY",
    "is_new_device": "UNRECOGNIZED_DEVICE",
    "card_not_present": "CARD_NOT_PRESENT_CHANNEL",
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r_earth_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * r_earth_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


@dataclass(slots=True)
class _TxSnapshot:
    timestamp: datetime
    amount: float
    merchant_id: str
    country: str
    latitude: float
    longitude: float


@dataclass(slots=True)
class _UserBaseline:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    home_country: str | None = None

    def update(self, amount: float, country: str) -> None:
        self.count += 1
        delta = amount - self.mean
        self.mean += delta / self.count
        delta2 = amount - self.mean
        self.m2 += delta * delta2
        if self.home_country is None:
            self.home_country = country

    @property
    def std(self) -> float:
        if self.count < 2:
            return max(25.0, self.mean * 0.45) if self.mean > 0 else 50.0
        return max(10.0, math.sqrt(self.m2 / (self.count - 1)))


class VelocityFeatureStore:
    """Thread-safe in-memory sliding-window feature store keyed by card_id and user_id."""

    def __init__(
        self,
        *,
        window_seconds: int = 3600,
        burst_window_seconds: int = 60,
    ) -> None:
        self._window_seconds = window_seconds
        self._burst_window_seconds = burst_window_seconds
        self._lock = RLock()
        self._card_history: dict[str, deque[_TxSnapshot]] = defaultdict(deque)
        self._user_baselines: dict[str, _UserBaseline] = defaultdict(_UserBaseline)

    def extract_features(
        self,
        tx: TransactionEvent,
        *,
        record_history: bool = True,
    ) -> EngineeredFeatures:
        """Compute streaming velocity, geospatial, and behavioral features for tx."""
        with self._lock:
            history = self._card_history[tx.card_id]
            now_ts = tx.timestamp.timestamp()

            # Evict events outside sliding 1h window relative to current event timestamp
            while history and (now_ts - history[0].timestamp.timestamp()) > self._window_seconds:
                history.popleft()

            baseline = self._user_baselines[tx.user_id]
            user_avg = baseline.mean if baseline.count > 0 else max(40.0, min(tx.amount, 120.0))
            user_std = baseline.std if baseline.count > 0 else max(35.0, user_avg * 0.5)
            home_country = tx.home_country or baseline.home_country or tx.country

            prior_count_1h = len(history)
            prior_sum_1h = sum(item.amount for item in history)
            prior_count_1m = sum(
                1 for item in history if 0.0 <= (now_ts - item.timestamp.timestamp()) <= self._burst_window_seconds
            )
            merchants_1h = {item.merchant_id for item in history} | {tx.merchant_id}
            countries_1h = {item.country for item in history} | {tx.country}

            if history:
                prev = history[-1]
                elapsed_sec = max(0.0, now_ts - prev.timestamp.timestamp())
                distance_km = haversine_km(prev.latitude, prev.longitude, tx.latitude, tx.longitude)
                elapsed_hours = max(elapsed_sec / 3600.0, 1.0 / 3600.0)
                travel_speed_kmh = distance_km / elapsed_hours if distance_km >= 5.0 else 0.0
            else:
                elapsed_sec = 3600.0
                distance_km = 0.0
                travel_speed_kmh = 0.0

            amount_log = math.log1p(tx.amount)
            amount_ratio = tx.amount / max(1.0, user_avg)
            amount_zscore = (tx.amount - user_avg) / max(1.0, user_std)

            hour = tx.timestamp.hour
            is_night = 1 if (hour < 6 or hour >= 23) else 0
            is_foreign = 1 if tx.country != home_country else 0
            is_high_risk = 1 if tx.merchant_category.lower() in HIGH_RISK_MCCS else 0

            features = EngineeredFeatures(
                amount_log=round(amount_log, 4),
                amount_to_user_avg_ratio=round(min(100.0, amount_ratio), 4),
                amount_zscore=round(max(-5.0, min(25.0, amount_zscore)), 4),
                tx_count_1m=prior_count_1m + 1,
                tx_count_1h=prior_count_1h + 1,
                amount_sum_1h=round(prior_sum_1h + tx.amount, 2),
                time_since_last_tx_sec=round(min(86400.0, elapsed_sec), 2),
                distinct_merchants_1h=len(merchants_1h),
                distinct_countries_1h=len(countries_1h),
                travel_speed_kmh=round(min(50000.0, travel_speed_kmh), 2),
                distance_from_prev_km=round(distance_km, 2),
                is_foreign_country=is_foreign,
                is_high_risk_mcc=is_high_risk,
                is_night_hour=is_night,
                is_new_device=1 if tx.is_new_device else 0,
                card_not_present=0 if tx.card_present else 1,
            )

            if record_history:
                history.append(
                    _TxSnapshot(
                        timestamp=tx.timestamp,
                        amount=tx.amount,
                        merchant_id=tx.merchant_id,
                        country=tx.country,
                        latitude=tx.latitude,
                        longitude=tx.longitude,
                    )
                )
            return features

    def update_user_baseline(self, tx: TransactionEvent) -> None:
        """Update long-term user spend baseline only on low-risk approved transactions."""
        with self._lock:
            self._user_baselines[tx.user_id].update(tx.amount, tx.home_country or tx.country)

    def clear(self) -> None:
        with self._lock:
            self._card_history.clear()
            self._user_baselines.clear()


def features_to_array(features: EngineeredFeatures) -> np.ndarray:
    """Convert EngineeredFeatures into a 2D (1, n_features) numpy float array."""
    row = [float(getattr(features, name)) for name in FEATURE_NAMES]
    return np.asarray([row], dtype=np.float64)
