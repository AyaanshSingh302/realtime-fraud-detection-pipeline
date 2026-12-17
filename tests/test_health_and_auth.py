"""Tests for liveness, readiness, Prometheus metrics, correlation headers, and API key auth."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_metrics_and_correlation_headers(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"

    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert "X-Correlation-ID" in live.headers
    assert "X-Process-Time-Ms" in live.headers

    ready = client.get("/health/ready", headers={"X-Correlation-ID": "corr-abc-789"})
    assert ready.status_code == 200
    assert ready.headers["X-Correlation-ID"] == "corr-abc-789"
    body = ready.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True
    assert body["broker_ready"] is True
    assert body["database_ok"] is True
    assert body["consumer_running"] is True

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "fraud_transactions_scored_total" in metrics.text

    stats = client.get("/api/v1/stats")
    assert stats.status_code == 200
    assert stats.json()["broker_backend"] == "memory"


def test_api_key_auth_enforced_when_configured(make_client) -> None:
    with make_client(api_keys=["fraud-api-secret"]) as auth_client:
        assert auth_client.get("/health/live").status_code == 200
        assert auth_client.get("/health/ready").status_code == 200

        assert auth_client.get("/api/v1/alerts").status_code == 401
        assert (
            auth_client.get("/api/v1/alerts", headers={"X-API-Key": "wrong"}).status_code == 401
        )
        assert (
            auth_client.get(
                "/api/v1/alerts",
                headers={"X-API-Key": "fraud-api-secret"},
            ).status_code
            == 200
        )
        assert (
            auth_client.get(
                "/api/v1/model/metrics",
                headers={"Authorization": "Bearer fraud-api-secret"},
            ).status_code
            == 200
        )
