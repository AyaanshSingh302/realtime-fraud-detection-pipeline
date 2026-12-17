"""Mock financial transaction generator simulating normal spending and realistic fraud attacks."""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.core.config import Settings
from app.core.metrics import PipelineMetrics
from app.models.schemas import SimulatorStatusResponse, TransactionEvent
from app.streaming.broker import EventBroker

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _CustomerPersona:
    user_id: str
    card_id: str
    device_id: str
    country: str
    city: str
    lat: float
    lon: float
    avg_spend: float


_HOME_HUBS: tuple[tuple[str, str, float, float], ...] = (
    ("US", "New York", 40.7128, -74.0060),
    ("US", "San Francisco", 37.7749, -122.4194),
    ("US", "Chicago", 41.8781, -87.6298),
    ("GB", "London", 51.5072, -0.1276),
    ("DE", "Berlin", 52.5200, 13.4050),
    ("IN", "Bengaluru", 12.9716, 77.5946),
    ("SG", "Singapore", 1.3521, 103.8198),
)

_FOREIGN_DESTINATIONS: tuple[tuple[str, str, float, float], ...] = (
    ("JP", "Tokyo", 35.6762, 139.6503),
    ("BR", "Sao Paulo", -23.5505, -46.6333),
    ("NG", "Lagos", 6.5244, 3.3792),
    ("AU", "Sydney", -33.8688, 151.2093),
    ("AE", "Dubai", 25.2048, 55.2708),
)

_NORMAL_MCCS: tuple[str, ...] = ("grocery", "restaurants", "utilities", "fuel", "electronics", "travel")
_FRAUD_MCCS: tuple[str, ...] = ("crypto_exchange", "wire_transfer", "luxury_retail", "gaming")


class TransactionSimulator:
    """Streams realistic normal & adversarial financial transactions into the event broker."""

    def __init__(
        self,
        *,
        settings: Settings,
        broker: EventBroker,
        metrics: PipelineMetrics,
        seed: int | None = None,
    ) -> None:
        self._settings = settings
        self._broker = broker
        self._metrics = metrics
        self._rng = random.Random(seed if seed is not None else settings.random_seed)
        self._personas = self._build_personas(25)
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._published_count = 0
        self._fraud_injected_count = 0
        self._tps = settings.simulator_default_tps
        self._fraud_rate = settings.simulator_default_fraud_rate

    @staticmethod
    def _build_personas(count: int) -> list[_CustomerPersona]:
        personas: list[_CustomerPersona] = []
        for idx in range(count):
            country, city, lat, lon = _HOME_HUBS[idx % len(_HOME_HUBS)]
            personas.append(
                _CustomerPersona(
                    user_id=f"user_{idx + 1001}",
                    card_id=f"card_{idx + 5001}",
                    device_id=f"dev_trusted_{idx + 101}",
                    country=country,
                    city=city,
                    lat=lat,
                    lon=lon,
                    avg_spend=float(35 + (idx % 6) * 20),
                )
            )
        return personas

    def generate_legitimate_tx(self, *, persona: _CustomerPersona | None = None) -> TransactionEvent:
        p = persona or self._rng.choice(self._personas)
        amount = round(max(3.5, self._rng.lognormvariate(3.6, 0.55)), 2)
        day_hour = self._rng.randint(8, 21)
        now = datetime.now(UTC).replace(hour=day_hour)
        return TransactionEvent(
            transaction_id=f"tx_{uuid.uuid4().hex[:16]}",
            user_id=p.user_id,
            card_id=p.card_id,
            merchant_id=f"merch_{self._rng.randint(100, 140)}",
            merchant_category=self._rng.choice(_NORMAL_MCCS),
            amount=amount,
            currency="USD",
            timestamp=now,
            country=p.country,
            city=p.city,
            latitude=round(p.lat + self._rng.uniform(-0.08, 0.08), 5),
            longitude=round(p.lon + self._rng.uniform(-0.08, 0.08), 5),
            device_id=p.device_id,
            is_new_device=False,
            card_present=self._rng.random() < 0.75,
            channel=self._rng.choice(["pos", "web", "mobile"]),
            home_country=p.country,
        )

    def generate_fraud_batch(
        self,
        *,
        archetype: str | None = None,
        persona: _CustomerPersona | None = None,
    ) -> list[TransactionEvent]:
        """Generate 1 or more transactions representing a concrete fraud attack pattern."""
        p = persona or self._rng.choice(self._personas)
        pattern = archetype or self._rng.choice(
            ["impossible_travel", "card_testing", "account_takeover"]
        )
        base_now = datetime.now(UTC)

        if pattern == "impossible_travel":
            # Legit home transaction followed 3 minutes later across the globe
            legit = TransactionEvent(
                transaction_id=f"tx_{uuid.uuid4().hex[:16]}",
                user_id=p.user_id,
                card_id=p.card_id,
                merchant_id="merch_home_01",
                merchant_category="grocery",
                amount=42.50,
                currency="USD",
                timestamp=base_now,
                country=p.country,
                city=p.city,
                latitude=p.lat,
                longitude=p.lon,
                device_id=p.device_id,
                is_new_device=False,
                card_present=True,
                channel="pos",
                home_country=p.country,
            )
            f_country, f_city, f_lat, f_lon = self._rng.choice(
                [d for d in _FOREIGN_DESTINATIONS if d[0] != p.country]
            )
            attack = TransactionEvent(
                transaction_id=f"tx_{uuid.uuid4().hex[:16]}",
                user_id=p.user_id,
                card_id=p.card_id,
                merchant_id=f"merch_foreign_{self._rng.randint(1, 9)}",
                merchant_category=self._rng.choice(_FRAUD_MCCS),
                amount=round(self._rng.uniform(1400.0, 4800.0), 2),
                currency="USD",
                timestamp=base_now + timedelta(seconds=120),
                country=f_country,
                city=f_city,
                latitude=f_lat,
                longitude=f_lon,
                device_id=f"dev_unknown_{uuid.uuid4().hex[:6]}",
                is_new_device=True,
                card_present=False,
                channel="web",
                home_country=p.country,
            )
            return [legit, attack]

        if pattern == "card_testing":
            burst: list[TransactionEvent] = []
            for idx in range(6):
                burst.append(
                    TransactionEvent(
                        transaction_id=f"tx_{uuid.uuid4().hex[:16]}",
                        user_id=p.user_id,
                        card_id=p.card_id,
                        merchant_id=f"merch_probe_{idx + 1}",
                        merchant_category=self._rng.choice(["gaming", "electronics", "crypto_exchange"]),
                        amount=round(self._rng.uniform(1.0, 9.5), 2),
                        currency="USD",
                        timestamp=base_now + timedelta(seconds=idx * 4),
                        country=p.country,
                        city=p.city,
                        latitude=p.lat,
                        longitude=p.lon,
                        device_id=f"dev_bot_{uuid.uuid4().hex[:6]}",
                        is_new_device=True,
                        card_present=False,
                        channel="api",
                        home_country=p.country,
                    )
                )
            return burst

        # account_takeover
        f_country, f_city, f_lat, f_lon = self._rng.choice(
            [d for d in _FOREIGN_DESTINATIONS if d[0] != p.country]
        )
        midnight = base_now.replace(hour=2, minute=15)
        return [
            TransactionEvent(
                transaction_id=f"tx_{uuid.uuid4().hex[:16]}",
                user_id=p.user_id,
                card_id=p.card_id,
                merchant_id=f"merch_ato_{self._rng.randint(1, 20)}",
                merchant_category=self._rng.choice(["crypto_exchange", "wire_transfer"]),
                amount=round(self._rng.uniform(3500.0, 9200.0), 2),
                currency="USD",
                timestamp=midnight,
                country=f_country,
                city=f_city,
                latitude=f_lat,
                longitude=f_lon,
                device_id=f"dev_takeover_{uuid.uuid4().hex[:6]}",
                is_new_device=True,
                card_present=False,
                channel="web",
                home_country=p.country,
            )
        ]

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def status(self) -> SimulatorStatusResponse:
        return SimulatorStatusResponse(
            running=self.is_running,
            broker_backend=self._settings.broker_backend,
            published_count=self._published_count,
            fraud_injected_count=self._fraud_injected_count,
            transactions_per_sec=self._tps,
            fraud_rate=self._fraud_rate,
        )

    async def start(
        self,
        *,
        transactions_per_sec: float = 5.0,
        fraud_rate: float = 0.15,
        max_transactions: int | None = None,
    ) -> SimulatorStatusResponse:
        await self.stop()
        self._tps = transactions_per_sec
        self._fraud_rate = fraud_rate
        self._running = True
        self._task = asyncio.create_task(
            self._run_loop(max_transactions=max_transactions),
            name="transaction-stream-simulator",
        )
        return self.status()

    async def stop(self) -> SimulatorStatusResponse:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        return self.status()

    async def _run_loop(self, *, max_transactions: int | None = None) -> None:
        interval = 1.0 / max(0.2, self._tps)
        sent_in_run = 0
        logger.info(
            "Transaction stream simulator started",
            extra={"tps": self._tps, "fraud_rate": self._fraud_rate, "max_transactions": max_transactions},
        )
        try:
            while self._running:
                if self._rng.random() < self._fraud_rate:
                    batch = self.generate_fraud_batch()
                    is_fraud = True
                else:
                    batch = [self.generate_legitimate_tx()]
                    is_fraud = False

                for tx in batch:
                    if not self._running or (max_transactions is not None and sent_in_run >= max_transactions):
                        self._running = False
                        return
                    await self._broker.publish(
                        self._settings.kafka_raw_topic,
                        tx.model_dump(mode="json"),
                        key=tx.card_id,
                    )
                    self._metrics.record_published(self._settings.kafka_raw_topic)
                    self._published_count += 1
                    sent_in_run += 1
                    if is_fraud:
                        self._fraud_injected_count += 1
                    await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Transaction simulator loop failed")
        finally:
            self._running = False
