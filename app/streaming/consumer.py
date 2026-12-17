"""Background stream consumer scoring raw transactions, publishing results, and routing DLQ."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime

from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import correlation_id_ctx
from app.core.metrics import PipelineMetrics
from app.db.store import FraudStore
from app.ml.scorer import FraudScorer
from app.models.schemas import ScoringResult, TransactionEvent
from app.services.alerting import AlertDispatcher
from app.streaming.broker import BrokerMessage, EventBroker

logger = logging.getLogger(__name__)


class FraudStreamConsumer:
    """Consumes raw transaction messages from the broker, scores them, and dispatches alerts."""

    def __init__(
        self,
        *,
        settings: Settings,
        broker: EventBroker,
        scorer: FraudScorer,
        store: FraudStore,
        alert_dispatcher: AlertDispatcher,
        metrics: PipelineMetrics,
    ) -> None:
        self._settings = settings
        self._broker = broker
        self._scorer = scorer
        self._store = store
        self._alerts = alert_dispatcher
        self._metrics = metrics
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._sse_subscribers: list[asyncio.Queue[ScoringResult]] = []

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.is_running:
            return
        self._running = True
        self._task = asyncio.create_task(self._consume_loop(), name="fraud-stream-consumer")
        # Yield briefly so subscriber queue/consumer registers before immediate publishes
        await asyncio.sleep(0)

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def process_raw_message(self, msg: BrokerMessage) -> ScoringResult | None:
        """Deserialize, validate, score, persist, and dispatch alerts for a single stream message."""
        self._metrics.record_consumed()
        try:
            raw_obj = json.loads(msg.value.decode("utf-8"))
            tx = TransactionEvent.model_validate(raw_obj)
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            self._metrics.record_dlq()
            dlq_payload = {
                "failed_at": datetime.now(UTC).isoformat(),
                "source_topic": msg.topic,
                "offset": msg.offset,
                "error": str(exc),
                "raw_payload": msg.value.decode("utf-8", errors="replace"),
            }
            logger.warning("Malformed transaction routed to DLQ", extra={"error": str(exc)})
            with suppress(Exception):
                await self._broker.publish(
                    self._settings.kafka_dlq_topic,
                    dlq_payload,
                    key=msg.key,
                )
                self._metrics.record_published(self._settings.kafka_dlq_topic)
            return None

        token = correlation_id_ctx.set(tx.transaction_id)
        try:
            result = self._scorer.score_transaction(tx, record_history=True)
            await self._alerts.dispatch_if_flagged(result, tx)
            self._store.save_scored_transaction(result)
            self._metrics.record_scored(
                risk_level=result.risk_level,
                decision=result.decision,
                risk_score=result.risk_score,
                latency_ms=result.scoring_latency_ms,
            )

            with suppress(Exception):
                await self._broker.publish(
                    self._settings.kafka_scored_topic,
                    result.model_dump(mode="json"),
                    key=result.card_id,
                )
                self._metrics.record_published(self._settings.kafka_scored_topic)

            for queue in list(self._sse_subscribers):
                if queue.full():
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                await queue.put(result)

            return result
        finally:
            correlation_id_ctx.reset(token)

    async def _consume_loop(self) -> None:
        logger.info(
            "Fraud stream consumer listening",
            extra={
                "topic": self._settings.kafka_raw_topic,
                "group": self._settings.kafka_consumer_group,
                "backend": self._settings.broker_backend,
            },
        )
        try:
            async for msg in self._broker.subscribe(
                self._settings.kafka_raw_topic,
                group_id=self._settings.kafka_consumer_group,
            ):
                if not self._running:
                    break
                await self.process_raw_message(msg)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Fraud stream consumer encountered an unexpected failure")
            self._running = False

    async def subscribe_scored_sse(self) -> AsyncIterator[str]:
        """Stream real-time ScoringResult objects as Server-Sent Events."""
        queue: asyncio.Queue[ScoringResult] = asyncio.Queue(maxsize=512)
        self._sse_subscribers.append(queue)
        try:
            while True:
                item = await queue.get()
                yield f"event: scored_transaction\ndata: {item.model_dump_json()}\n\n"
        finally:
            if queue in self._sse_subscribers:
                self._sse_subscribers.remove(queue)
