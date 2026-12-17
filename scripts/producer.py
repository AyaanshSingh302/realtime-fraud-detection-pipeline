"""Standalone CLI producer streaming mock financial transactions to Kafka or FastAPI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
from aiokafka import AIOKafkaProducer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings
from app.core.metrics import PipelineMetrics
from app.streaming.broker import InMemoryStreamBroker
from app.streaming.simulator import TransactionSimulator


async def _run_producer(
    *,
    mode: str,
    bootstrap_servers: str,
    topic: str,
    api_url: str,
    tps: float,
    fraud_rate: float,
    count: int,
) -> None:
    settings = Settings()
    sim = TransactionSimulator(
        settings=settings,
        broker=InMemoryStreamBroker(),
        metrics=PipelineMetrics(),
    )

    interval = 1.0 / max(0.2, tps)
    sent = 0

    if mode == "kafka":
        producer = AIOKafkaProducer(bootstrap_servers=bootstrap_servers)
        await producer.start()
        try:
            while sent < count:
                batch = (
                    sim.generate_fraud_batch()
                    if sim._rng.random() < fraud_rate
                    else [sim.generate_legitimate_tx()]
                )
                for tx in batch:
                    if sent >= count:
                        break
                    await producer.send_and_wait(
                        topic,
                        key=tx.card_id.encode("utf-8"),
                        value=tx.model_dump_json().encode("utf-8"),
                    )
                    sent += 1
                    print(f"[kafka:{topic}] published {tx.transaction_id} amount={tx.amount} mcc={tx.merchant_category}")
                    await asyncio.sleep(interval)
        finally:
            await producer.stop()
        return

    async with httpx.AsyncClient(timeout=5.0) as client:
        while sent < count:
            batch = (
                sim.generate_fraud_batch()
                if sim._rng.random() < fraud_rate
                else [sim.generate_legitimate_tx()]
            )
            for tx in batch:
                if sent >= count:
                    break
                resp = await client.post(
                    f"{api_url.rstrip('/')}/api/v1/stream/publish",
                    content=tx.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )
                resp.raise_for_status()
                sent += 1
                print(f"[http] queued {tx.transaction_id} amount={tx.amount} mcc={tx.merchant_category}")
                await asyncio.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock financial transaction stream producer.")
    parser.add_argument("--mode", choices=["http", "kafka"], default="http")
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--topic", default="transactions.raw")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--tps", type=float, default=5.0)
    parser.add_argument("--fraud-rate", type=float, default=0.20)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()

    asyncio.run(
        _run_producer(
            mode=args.mode,
            bootstrap_servers=args.bootstrap_servers,
            topic=args.topic,
            api_url=args.api_url,
            tps=args.tps,
            fraud_rate=args.fraud_rate,
            count=args.count,
        )
    )


if __name__ == "__main__":
    main()
