"""Tests for async streaming broker -> consumer -> alerts, cooldown dedup, webhooks, DLQ, and simulator."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from app.services.alerting import compute_webhook_signature


def test_stream_publish_consumer_webhook_cooldown_and_dlq(make_client) -> None:
    webhook_calls: list[dict[str, object]] = []

    def _mock_webhook(request: httpx.Request) -> httpx.Response:
        sig = request.headers.get("X-Fraud-Signature")
        expected = compute_webhook_signature("test-secret", request.content)
        assert sig == expected
        webhook_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(202, json={"ok": True})

    transport = httpx.MockTransport(_mock_webhook)
    with make_client(
        http_transport=transport,
        alert_webhook_urls=["https://hooks.internal.local/fraud-alerts"],
        alert_webhook_secret="test-secret",
        alert_cooldown_seconds=60,
    ) as client:
        t0 = datetime.now(UTC)

        # 1) Publish normal transaction via stream endpoint
        p1 = client.post(
            "/api/v1/stream/publish",
            json={
                "transaction_id": "tx_stream_1",
                "user_id": "user_stream_1",
                "card_id": "card_stream_1",
                "merchant_id": "merch_1",
                "merchant_category": "grocery",
                "amount": 35.0,
                "timestamp": t0.isoformat(),
                "country": "US",
                "city": "New York",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "device_id": "dev_1",
                "home_country": "US",
            },
        )
        assert p1.status_code == 202

        # 2) Publish two rapid impossible-travel fraud attacks on the same card within cooldown
        for idx, (city, lat, lon, amt) in enumerate(
            [
                ("Tokyo", 35.6762, 139.6503, 3900.0),
                ("Lagos", 6.5244, 3.3792, 4200.0),
            ],
            start=1,
        ):
            resp = client.post(
                "/api/v1/stream/publish",
                json={
                    "transaction_id": f"tx_stream_attack_{idx}",
                    "user_id": "user_stream_1",
                    "card_id": "card_stream_1",
                    "merchant_id": f"merch_bad_{idx}",
                    "merchant_category": "crypto_exchange",
                    "amount": amt,
                    "timestamp": (t0 + timedelta(seconds=60 * idx)).isoformat(),
                    "country": "JP" if idx == 1 else "NG",
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "device_id": f"dev_bad_{idx}",
                    "is_new_device": True,
                    "card_present": False,
                    "channel": "web",
                    "home_country": "US",
                },
            )
            assert resp.status_code == 202

        # Poll briefly until background consumer processes all 3 events
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = client.get("/api/v1/stats").json()
            if stats["metrics"]["transactions_scored_total"] >= 3:
                break
            time.sleep(0.05)

        stats = client.get("/api/v1/stats").json()
        assert stats["metrics"]["transactions_scored_total"] == 3
        # Second attack on same card within 60s cooldown was suppressed instead of double-alerting
        assert stats["metrics"]["alerts_suppressed_total"] == 1
        assert len(webhook_calls) == 1

        # Verify persisted alert and status update workflow
        alerts_resp = client.get("/api/v1/alerts", params={"card_id": "card_stream_1"})
        assert alerts_resp.status_code == 200
        alerts_data = alerts_resp.json()
        assert alerts_data["total"] == 1
        alert = alerts_data["alerts"][0]
        assert alert["risk_level"] == "CRITICAL"
        assert alert["suppressed_duplicates"] == 1
        assert alert["webhook_delivered"] is True

        patch_resp = client.patch(
            f"/api/v1/alerts/{alert['alert_id']}",
            json={"status": "ACKNOWLEDGED"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["status"] == "ACKNOWLEDGED"

        recent = client.get("/api/v1/transactions/recent")
        assert recent.status_code == 200
        assert len(recent.json()) == 3

        assert client.get("/api/v1/alerts/nonexistent-id").status_code == 404
        assert (
            client.patch("/api/v1/alerts/nonexistent-id", json={"status": "RESOLVED"}).status_code
            == 404
        )


def test_malformed_stream_message_routes_to_dlq_and_model_retrains(make_client) -> None:
    from app.streaming.broker import BrokerMessage

    with make_client() as client:
        container = client.app.state.container
        msg = BrokerMessage(
            topic=container.settings.kafka_raw_topic,
            key="bad-key",
            value=b"{corrupt-payload",
            offset=0,
        )
        res = client.portal.call(container.consumer.process_raw_message, msg)
        assert res is None

        stats = client.get("/api/v1/stats").json()
        assert stats["metrics"]["dlq_messages_total"] == 1

        retrain = client.post("/api/v1/model/retrain", params={"n_samples": 1200})
        assert retrain.status_code == 200
        assert retrain.json()["training_samples"] == 960
        assert retrain.json()["roc_auc"] >= 0.90


def test_simulator_streams_and_scores_end_to_end(client: TestClient) -> None:
    start_resp = client.post(
        "/api/v1/stream/simulate",
        json={"transactions_per_sec": 80.0, "fraud_rate": 0.35, "max_transactions": 15},
    )
    assert start_resp.status_code == 200

    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        stats = client.get("/api/v1/stats").json()
        if stats["metrics"]["transactions_scored_total"] >= 15:
            break
        time.sleep(0.05)

    stop_resp = client.post("/api/v1/stream/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["running"] is False

    final_stats = client.get("/api/v1/stats").json()
    assert final_stats["metrics"]["transactions_scored_total"] == 15
    assert final_stats["simulator"]["published_count"] == 15
