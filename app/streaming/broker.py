"""Async streaming broker abstraction supporting Apache Kafka (aiokafka) and in-memory topics."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

from app.core.config import Settings
from app.core.exceptions import BrokerError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BrokerMessage:
    """Message envelope emitted by any streaming broker implementation."""

    topic: str
    key: str | None
    value: bytes
    offset: int = 0
    partition: int = 0


class EventBroker(Protocol):
    """Unified async pub/sub interface for Kafka and local in-memory stream testing."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def publish(self, topic: str, payload: dict[str, Any] | bytes, *, key: str | None = None) -> None: ...
    def subscribe(self, topic: str, *, group_id: str) -> AsyncIterator[BrokerMessage]: ...
    def is_ready(self) -> bool: ...


class InMemoryStreamBroker:
    """Zero-dependency async topic broker preserving per-topic ordering and multi-subscriber fanout."""

    def __init__(self, max_queue_size: int = 10000) -> None:
        self._max_queue_size = max_queue_size
        self._started = False
        self._offsets: dict[str, int] = defaultdict(int)
        self._subscribers: dict[str, list[asyncio.Queue[BrokerMessage | None]]] = defaultdict(list)
        self._history: dict[str, list[BrokerMessage]] = defaultdict(list)

    async def start(self) -> None:
        self._started = True
        logger.info("Started InMemoryStreamBroker")

    async def stop(self) -> None:
        self._started = False
        for queues in self._subscribers.values():
            for q in queues:
                await q.put(None)
        self._subscribers.clear()
        logger.info("Stopped InMemoryStreamBroker")

    async def publish(
        self,
        topic: str,
        payload: dict[str, Any] | bytes,
        *,
        key: str | None = None,
    ) -> None:
        if not self._started:
            raise BrokerError("InMemoryStreamBroker is not started.")

        raw = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload, default=str).encode("utf-8")
        offset = self._offsets[topic]
        self._offsets[topic] += 1
        msg = BrokerMessage(topic=topic, key=key, value=bytes(raw), offset=offset, partition=0)
        self._history[topic].append(msg)
        if len(self._history[topic]) > 500:
            self._history[topic] = self._history[topic][-500:]

        for queue in list(self._subscribers.get(topic, [])):
            await queue.put(msg)

    async def subscribe(self, topic: str, *, group_id: str) -> AsyncIterator[BrokerMessage]:
        queue: asyncio.Queue[BrokerMessage | None] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers[topic].append(queue)
        try:
            while self._started:
                msg = await queue.get()
                if msg is None:
                    break
                yield msg
        finally:
            if queue in self._subscribers[topic]:
                self._subscribers[topic].remove(queue)

    def get_topic_messages(self, topic: str) -> list[BrokerMessage]:
        return list(self._history.get(topic, []))

    def is_ready(self) -> bool:
        return self._started


class KafkaStreamBroker:
    """Production Apache Kafka / Redpanda streaming broker backed by aiokafka."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._producer: AIOKafkaProducer | None = None
        self._consumers: list[AIOKafkaConsumer] = []
        self._ready = False

    async def start(self) -> None:
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self._settings.kafka_bootstrap_servers,
            acks="all",
            enable_idempotence=True,
        )
        # Retry briefly during Docker Compose startup while Kafka finishes leader election
        last_exc: Exception | None = None
        for attempt in range(1, 8):
            try:
                await self._producer.start()
                self._ready = True
                logger.info(
                    "Connected KafkaStreamBroker producer",
                    extra={"bootstrap_servers": self._settings.kafka_bootstrap_servers},
                )
                return
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Waiting for Kafka broker readiness",
                    extra={"attempt": attempt, "error": str(exc)},
                )
                await asyncio.sleep(min(2.0 * attempt, 5.0))
        raise BrokerError(
            f"Could not connect to Kafka at '{self._settings.kafka_bootstrap_servers}': {last_exc}"
        )

    async def stop(self) -> None:
        self._ready = False
        for consumer in list(self._consumers):
            try:
                await consumer.stop()
            except Exception:
                pass
        self._consumers.clear()
        if self._producer is not None:
            try:
                await self._producer.stop()
            except Exception:
                pass
            self._producer = None

    async def publish(
        self,
        topic: str,
        payload: dict[str, Any] | bytes,
        *,
        key: str | None = None,
    ) -> None:
        if self._producer is None or not self._ready:
            raise BrokerError("Kafka producer is not connected.")
        raw = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload, default=str).encode("utf-8")
        key_bytes = key.encode("utf-8") if key else None
        try:
            await self._producer.send_and_wait(topic, value=bytes(raw), key=key_bytes)
        except Exception as exc:
            raise BrokerError(f"Kafka publish to '{topic}' failed: {exc}") from exc

    async def subscribe(self, topic: str, *, group_id: str) -> AsyncIterator[BrokerMessage]:
        consumer = AIOKafkaConsumer(
            topic,
            bootstrap_servers=self._settings.kafka_bootstrap_servers,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
        )
        await consumer.start()
        self._consumers.append(consumer)
        try:
            async for record in consumer:
                yield BrokerMessage(
                    topic=record.topic,
                    key=record.key.decode("utf-8", errors="replace") if record.key else None,
                    value=bytes(record.value or b""),
                    offset=int(record.offset),
                    partition=int(record.partition),
                )
        finally:
            if consumer in self._consumers:
                self._consumers.remove(consumer)
            await consumer.stop()

    def is_ready(self) -> bool:
        return self._ready


def build_broker(settings: Settings) -> EventBroker:
    if settings.broker_backend == "kafka":
        return KafkaStreamBroker(settings)
    return InMemoryStreamBroker()
