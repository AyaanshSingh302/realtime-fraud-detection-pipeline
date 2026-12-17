"""End-to-end streaming demo: train/load model, stream transactions, trigger alerts & signed webhooks."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.deps import PipelineContainer
from app.core.config import Settings
from app.services.alerting import compute_webhook_signature
from app.streaming.simulator import TransactionSimulator


async def _run_demo() -> None:
    received_webhooks: list[dict[str, object]] = []

    def _webhook_handler(request: httpx.Request) -> httpx.Response:
        sig = request.headers.get("X-Fraud-Signature", "")
        expected = compute_webhook_signature("demo-secret", request.content)
        assert sig == expected, f"Webhook HMAC mismatch: {sig} != {expected}"
        received_webhooks.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        settings = Settings(
            app_env="test",
            log_level="WARNING",
            data_dir=tmp_dir,
            sqlite_db_path=tmp_dir / "demo_fraud.db",
            model_dir=tmp_dir / "models",
            broker_backend="memory",
            alert_webhook_urls=["https://hooks.example.local/fraud"],
            alert_webhook_secret="demo-secret",
            alert_cooldown_seconds=30,
        )
        container = PipelineContainer.create(
            settings,
            http_transport=httpx.MockTransport(_webhook_handler),
        )
        await container.start()
        try:
            print("1) Model evaluation metrics:")
            print(json.dumps(container.scorer.get_metrics().model_dump(mode="json"), indent=2))

            sim = TransactionSimulator(
                settings=settings,
                broker=container.broker,
                metrics=container.metrics,
                seed=7,
            )

            print("\n2) Streaming 8 legitimate transactions + impossible travel + card testing...")
            for idx in range(8):
                tx = sim.generate_legitimate_tx(persona=sim._personas[idx + 2])
                await container.broker.publish(settings.kafka_raw_topic, tx.model_dump(mode="json"), key=tx.card_id)

            for tx in sim.generate_fraud_batch(archetype="impossible_travel", persona=sim._personas[0]):
                await container.broker.publish(settings.kafka_raw_topic, tx.model_dump(mode="json"), key=tx.card_id)

            for tx in sim.generate_fraud_batch(archetype="card_testing", persona=sim._personas[1]):
                await container.broker.publish(settings.kafka_raw_topic, tx.model_dump(mode="json"), key=tx.card_id)

            # Publish a malformed event to verify DLQ isolation
            await container.broker.publish(settings.kafka_raw_topic, b"{malformed-json", key="bad-key")

            # Wait briefly for async consumer to drain all queued messages
            for _ in range(40):
                snap = container.metrics.snapshot()
                if snap["transactions_consumed_total"] >= 17:
                    break
                await asyncio.sleep(0.05)

            print("\n3) Pipeline telemetry snapshot:")
            print(json.dumps(container.metrics.snapshot(), indent=2))

            alerts, total_alerts = container.store.list_alerts(limit=10)
            print(f"\n4) Triggered alerts ({total_alerts} total), webhooks delivered={len(received_webhooks)}:")
            for alert in alerts:
                print(
                    f"   - [{alert.risk_level}] {alert.alert_id} | card={alert.card_id} "
                    f"| score={alert.risk_score} | reasons={alert.reason_codes} "
                    f"| suppressed={alert.suppressed_duplicates} | webhook_delivered={alert.webhook_delivered}"
                )

            assert total_alerts >= 2, "Expected automated alerts for fraud attacks"
            assert len(received_webhooks) == total_alerts, "Expected verified HMAC webhooks"
            assert container.metrics.snapshot()["dlq_messages_total"] == 1
            print("\nEnd-to-end streaming demo PASSED.")
        finally:
            await container.stop()


if __name__ == "__main__":
    asyncio.run(_run_demo())
