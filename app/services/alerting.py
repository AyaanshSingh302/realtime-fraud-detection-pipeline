"""Automated alert evaluation, deduplication, persistence, SSE fanout, and signed webhooks."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx

from app.core.config import Settings
from app.core.metrics import PipelineMetrics
from app.db.store import FraudStore
from app.models.schemas import AlertRecord, AlertStatus, ScoringResult, TransactionEvent
from app.streaming.broker import EventBroker

logger = logging.getLogger(__name__)


def compute_webhook_signature(secret: str, payload_bytes: bytes) -> str:
    """Compute HMAC-SHA256 webhook signature header value."""
    digest = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class AlertDispatcher:
    """Deduplicates, persists, streams, and dispatches automated fraud alerts."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: FraudStore,
        broker: EventBroker,
        metrics: PipelineMetrics,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._broker = broker
        self._metrics = metrics
        self._http_transport = http_transport
        self._sse_subscribers: list[asyncio.Queue[AlertRecord]] = []

    def _build_reason_codes(self, result: ScoringResult) -> list[str]:
        codes: list[str] = []
        seen: set[str] = set()
        for rule in result.triggered_rules:
            if rule not in seen:
                seen.add(rule)
                codes.append(rule)
        for driver in result.top_drivers:
            if driver.reason_code not in seen:
                seen.add(driver.reason_code)
                codes.append(driver.reason_code)
        return codes[:6]

    async def dispatch_if_flagged(
        self,
        result: ScoringResult,
        tx: TransactionEvent,
    ) -> AlertRecord | None:
        """Raise and dispatch an automated alert when transaction risk is HIGH or CRITICAL."""
        if result.risk_level not in ("HIGH", "CRITICAL"):
            return None

        existing = self._store.get_recent_alert_for_card(
            result.card_id,
            within_seconds=self._settings.alert_cooldown_seconds,
        )
        if existing is not None:
            updated = self._store.increment_suppressed(existing.alert_id)
            self._metrics.record_alert(result.risk_level, suppressed=True)
            result.alert_id = existing.alert_id
            result.alert_dispatched = False
            logger.info(
                "Suppressed duplicate alert within cooldown window",
                extra={
                    "alert_id": existing.alert_id,
                    "card_id": result.card_id,
                    "transaction_id": result.transaction_id,
                },
            )
            return updated or existing

        now = datetime.now(UTC)
        reason_codes = self._build_reason_codes(result)
        summary = (
            f"{result.risk_level} fraud alert for card {result.card_id} "
            f"({result.amount:.2f} {result.currency} at {result.merchant_category} in {result.country}, "
            f"risk_score={result.risk_score:.3f}, decision={result.decision})"
        )

        alert = AlertRecord(
            alert_id=str(uuid.uuid4()),
            transaction_id=result.transaction_id,
            user_id=result.user_id,
            card_id=result.card_id,
            risk_score=result.risk_score,
            risk_level=result.risk_level,
            decision=result.decision,
            reason_codes=reason_codes,
            summary=summary,
            status="OPEN",
            suppressed_duplicates=0,
            webhook_delivered=False,
            webhook_attempts=0,
            transaction_snapshot=tx.model_dump(mode="json"),
            created_at=now,
            updated_at=now,
        )
        self._store.save_alert(alert)
        self._metrics.record_alert(result.risk_level, suppressed=False)

        result.alert_id = alert.alert_id
        result.alert_dispatched = True

        # Publish downstream alert event to Kafka / memory topic
        if self._broker.is_ready():
            try:
                await self._broker.publish(
                    self._settings.kafka_alert_topic,
                    alert.model_dump(mode="json"),
                    key=alert.card_id,
                )
                self._metrics.record_published(self._settings.kafka_alert_topic)
            except Exception as exc:
                logger.warning(
                    "Failed to publish alert event to broker",
                    extra={"alert_id": alert.alert_id, "error": str(exc)},
                )

        # Deliver to configured signed webhooks
        if self._settings.alert_webhook_urls:
            delivered, attempts = await self._deliver_webhooks(alert)
            updated_alert = self._store.update_webhook_status(
                alert.alert_id,
                delivered=delivered,
                attempts=attempts,
            )
            if updated_alert is not None:
                alert = updated_alert

        # Fanout to active SSE dashboard listeners
        for queue in list(self._sse_subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await queue.put(alert)

        logger.warning(
            "Automated fraud alert triggered",
            extra={
                "alert_id": alert.alert_id,
                "transaction_id": alert.transaction_id,
                "risk_level": alert.risk_level,
                "risk_score": alert.risk_score,
                "reason_codes": alert.reason_codes,
            },
        )
        return alert

    async def _deliver_webhooks(self, alert: AlertRecord) -> tuple[bool, int]:
        payload_bytes = json.dumps(
            {
                "event": "fraud.alert.triggered",
                "alert": alert.model_dump(mode="json"),
            },
            default=str,
        ).encode("utf-8")
        signature = compute_webhook_signature(self._settings.alert_webhook_secret, payload_bytes)
        headers = {
            "Content-Type": "application/json",
            "X-Fraud-Alert-ID": alert.alert_id,
            "X-Fraud-Risk-Level": alert.risk_level,
            "X-Fraud-Signature": signature,
        }

        total_attempts = 0
        all_ok = True
        client_kwargs: dict[str, object] = {
            "timeout": self._settings.alert_webhook_timeout_seconds
        }
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:  # type: ignore[arg-type]
            for url in self._settings.alert_webhook_urls:
                url_delivered = False
                for attempt in range(self._settings.alert_webhook_max_retries + 1):
                    total_attempts += 1
                    try:
                        resp = await client.post(url, content=payload_bytes, headers=headers)
                        if 200 <= resp.status_code < 300:
                            url_delivered = True
                            self._metrics.record_webhook("success")
                            break
                        self._metrics.record_webhook(f"http_{resp.status_code}")
                    except Exception as exc:
                        self._metrics.record_webhook("error")
                        logger.warning(
                            "Webhook delivery attempt failed",
                            extra={"url": url, "attempt": attempt + 1, "error": str(exc)},
                        )
                    if attempt < self._settings.alert_webhook_max_retries:
                        await asyncio.sleep(0.15 * (2**attempt))
                if not url_delivered:
                    all_ok = False

        return all_ok, total_attempts

    async def subscribe_sse(self) -> AsyncIterator[str]:
        """Yield Server-Sent Events whenever new fraud alerts are raised."""
        queue: asyncio.Queue[AlertRecord] = asyncio.Queue(maxsize=256)
        self._sse_subscribers.append(queue)
        try:
            while True:
                alert = await queue.get()
                yield f"event: alert\ndata: {alert.model_dump_json()}\n\n"
        finally:
            if queue in self._sse_subscribers:
                self._sse_subscribers.remove(queue)

    def update_status(self, alert_id: str, status: AlertStatus) -> AlertRecord | None:
        return self._store.update_alert_status(alert_id, status)
