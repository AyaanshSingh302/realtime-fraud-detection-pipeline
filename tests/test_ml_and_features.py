"""Tests for sliding-window velocity features, Scikit-learn model scoring, and guardrails."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from app.ml.features import VelocityFeatureStore, haversine_km
from app.models.schemas import TransactionEvent


def _make_tx(**overrides) -> TransactionEvent:
    base = {
        "transaction_id": "tx_base_1",
        "user_id": "user_100",
        "card_id": "card_100",
        "merchant_id": "merch_grocery_1",
        "merchant_category": "grocery",
        "amount": 48.20,
        "currency": "USD",
        "timestamp": datetime(2026, 12, 17, 14, 0, 0, tzinfo=UTC),
        "country": "US",
        "city": "New York",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "device_id": "dev_iphone_1",
        "is_new_device": False,
        "card_present": True,
        "channel": "pos",
        "home_country": "US",
    }
    base.update(overrides)
    return TransactionEvent(**base)


def test_haversine_and_velocity_feature_store() -> None:
    # NYC to Tokyo is > 10,000 km
    dist = haversine_km(40.7128, -74.0060, 35.6762, 139.6503)
    assert 10500.0 < dist < 11200.0

    store = VelocityFeatureStore(window_seconds=3600, burst_window_seconds=60)
    t0 = datetime(2026, 12, 17, 14, 0, 0, tzinfo=UTC)

    tx1 = _make_tx(transaction_id="tx_1", amount=50.0, timestamp=t0)
    f1 = store.extract_features(tx1)
    store.update_user_baseline(tx1)
    assert f1.tx_count_1m == 1
    assert f1.tx_count_1h == 1
    assert f1.travel_speed_kmh == 0.0

    # Impossible travel 2 minutes later in Tokyo
    tx2 = _make_tx(
        transaction_id="tx_2",
        amount=3200.0,
        timestamp=t0 + timedelta(seconds=120),
        country="JP",
        city="Tokyo",
        latitude=35.6762,
        longitude=139.6503,
        is_new_device=True,
        card_present=False,
        merchant_category="crypto_exchange",
    )
    f2 = store.extract_features(tx2)
    assert f2.tx_count_1m == 1
    assert f2.tx_count_1h == 2
    assert f2.distinct_countries_1h == 2
    assert f2.distance_from_prev_km > 10000.0
    assert f2.travel_speed_kmh > 10000.0
    assert f2.is_foreign_country == 1
    assert f2.is_high_risk_mcc == 1

    # Third transaction 15 seconds later increments 1m burst count
    tx3 = _make_tx(
        transaction_id="tx_3",
        amount=120.0,
        timestamp=t0 + timedelta(seconds=135),
        country="JP",
        city="Tokyo",
        latitude=35.6762,
        longitude=139.6503,
    )
    f3 = store.extract_features(tx3)
    assert f3.tx_count_1m == 2
    assert f3.tx_count_1h == 3


def test_realtime_scoring_legitimate_vs_fraud_and_batch(client: TestClient) -> None:
    metrics_resp = client.get("/api/v1/model/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["roc_auc"] >= 0.90
    assert m["anomaly_roc_auc"] >= 0.80

    t0 = datetime(2026, 12, 17, 15, 0, 0, tzinfo=UTC)

    # Normal transaction -> LOW / APPROVE
    legit_payload = _make_tx(transaction_id="tx_legit_1", timestamp=t0, amount=42.0).model_dump(mode="json")
    r_legit = client.post("/api/v1/score", json=legit_payload)
    assert r_legit.status_code == 200
    legit_res = r_legit.json()
    assert legit_res["risk_level"] in ("LOW", "MEDIUM")
    assert legit_res["decision"] in ("APPROVE", "MONITOR")
    assert legit_res["alert_dispatched"] is False

    # Impossible travel + high amount + new device + crypto -> CRITICAL / BLOCK_AND_ALERT
    attack_payload = _make_tx(
        transaction_id="tx_attack_1",
        timestamp=t0 + timedelta(seconds=90),
        amount=4800.0,
        country="JP",
        city="Tokyo",
        latitude=35.6762,
        longitude=139.6503,
        device_id="dev_unknown_99",
        is_new_device=True,
        card_present=False,
        channel="web",
        merchant_category="crypto_exchange",
    ).model_dump(mode="json")
    r_attack = client.post("/api/v1/score", json=attack_payload)
    assert r_attack.status_code == 200
    attack_res = r_attack.json()
    assert attack_res["risk_level"] == "CRITICAL"
    assert attack_res["decision"] == "BLOCK_AND_ALERT"
    assert attack_res["risk_score"] >= 0.85
    assert "IMPOSSIBLE_TRAVEL_VELOCITY" in attack_res["triggered_rules"]
    assert attack_res["alert_dispatched"] is True
    assert attack_res["alert_id"] is not None
    assert len(attack_res["top_drivers"]) >= 1

    # Batch scoring endpoint handles card-testing burst
    burst_txs = [
        _make_tx(
            transaction_id=f"tx_burst_{i}",
            user_id="user_burst",
            card_id="card_burst",
            merchant_id=f"merch_{i}",
            amount=2.50,
            timestamp=t0 + timedelta(seconds=i * 3),
            is_new_device=True,
            card_present=False,
            channel="api",
        ).model_dump(mode="json")
        for i in range(6)
    ]
    r_batch = client.post("/api/v1/score/batch", json={"transactions": burst_txs})
    assert r_batch.status_code == 200
    assert r_batch.json()["total"] == 6
    assert r_batch.json()["flagged_count"] >= 1
