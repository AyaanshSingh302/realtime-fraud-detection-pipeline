"""Application container lifecycle and FastAPI dependency injection."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from fastapi import Request

from app.core.config import Settings
from app.core.metrics import PipelineMetrics
from app.db.store import FraudStore
from app.ml.features import VelocityFeatureStore
from app.ml.scorer import FraudScorer
from app.services.alerting import AlertDispatcher
from app.streaming.broker import EventBroker, build_broker
from app.streaming.consumer import FraudStreamConsumer
from app.streaming.simulator import TransactionSimulator


@dataclass(slots=True)
class PipelineContainer:
    """Holds long-lived ML, broker, consumer, and alerting services."""

    settings: Settings
    metrics: PipelineMetrics
    store: FraudStore
    feature_store: VelocityFeatureStore
    scorer: FraudScorer
    broker: EventBroker
    alert_dispatcher: AlertDispatcher
    consumer: FraudStreamConsumer
    simulator: TransactionSimulator

    @classmethod
    def create(
        cls,
        settings: Settings,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> PipelineContainer:
        settings.ensure_directories()
        metrics = PipelineMetrics()
        store = FraudStore(settings.sqlite_db_path)
        feature_store = VelocityFeatureStore(
            window_seconds=settings.feature_window_seconds,
            burst_window_seconds=settings.burst_window_seconds,
        )
        scorer = FraudScorer(settings, feature_store)
        broker = build_broker(settings)
        alert_dispatcher = AlertDispatcher(
            settings=settings,
            store=store,
            broker=broker,
            metrics=metrics,
            http_transport=http_transport,
        )
        consumer = FraudStreamConsumer(
            settings=settings,
            broker=broker,
            scorer=scorer,
            store=store,
            alert_dispatcher=alert_dispatcher,
            metrics=metrics,
        )
        simulator = TransactionSimulator(
            settings=settings,
            broker=broker,
            metrics=metrics,
        )
        return cls(
            settings=settings,
            metrics=metrics,
            store=store,
            feature_store=feature_store,
            scorer=scorer,
            broker=broker,
            alert_dispatcher=alert_dispatcher,
            consumer=consumer,
            simulator=simulator,
        )

    async def start(self) -> None:
        await self.broker.start()
        if self.settings.stream_consumer_enabled:
            await self.consumer.start()

    async def stop(self) -> None:
        await self.simulator.stop()
        await self.consumer.stop()
        await self.broker.stop()
        self.store.close()


def get_container(request: Request) -> PipelineContainer:
    return request.app.state.container  # type: ignore[no-any-return]
