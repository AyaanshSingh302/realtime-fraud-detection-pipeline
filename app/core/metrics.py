"""Thread-safe pipeline telemetry counters and Prometheus metrics exposition."""

from __future__ import annotations

from collections import Counter
from threading import Lock


class PipelineMetrics:
    """Tracks real-time scoring throughput, latency, risk tiers, alerts, and DLQ counts."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._scored_by_level: Counter[str] = Counter()
        self._decisions: Counter[str] = Counter()
        self._stream_published: Counter[str] = Counter()
        self._stream_consumed: int = 0
        self._dlq_count: int = 0
        self._alerts_created: Counter[str] = Counter()
        self._alerts_suppressed: int = 0
        self._webhook_deliveries: Counter[str] = Counter()
        self._scoring_ms_sum: float = 0.0
        self._scoring_ms_count: int = 0
        self._risk_score_sum: float = 0.0

    def record_scored(
        self,
        *,
        risk_level: str,
        decision: str,
        risk_score: float,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._scored_by_level[risk_level] += 1
            self._decisions[decision] += 1
            self._scoring_ms_sum += max(0.0, latency_ms)
            self._scoring_ms_count += 1
            self._risk_score_sum += max(0.0, min(1.0, risk_score))

    def record_published(self, topic: str, count: int = 1) -> None:
        with self._lock:
            self._stream_published[topic] += count

    def record_consumed(self) -> None:
        with self._lock:
            self._stream_consumed += 1

    def record_dlq(self) -> None:
        with self._lock:
            self._dlq_count += 1

    def record_alert(self, risk_level: str, *, suppressed: bool = False) -> None:
        with self._lock:
            if suppressed:
                self._alerts_suppressed += 1
            else:
                self._alerts_created[risk_level] += 1

    def record_webhook(self, status: str) -> None:
        with self._lock:
            self._webhook_deliveries[status] += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            total_scored = self._scoring_ms_count
            avg_latency_ms = round(self._scoring_ms_sum / total_scored, 3) if total_scored else 0.0
            avg_risk = round(self._risk_score_sum / total_scored, 4) if total_scored else 0.0
            return {
                "transactions_scored_total": total_scored,
                "transactions_consumed_total": self._stream_consumed,
                "dlq_messages_total": self._dlq_count,
                "risk_levels": dict(self._scored_by_level),
                "decisions": dict(self._decisions),
                "alerts_created": dict(self._alerts_created),
                "alerts_suppressed_total": self._alerts_suppressed,
                "webhook_deliveries": dict(self._webhook_deliveries),
                "topics_published": dict(self._stream_published),
                "avg_scoring_latency_ms": avg_latency_ms,
                "avg_risk_score": avg_risk,
            }

    def to_prometheus_text(self) -> str:
        with self._lock:
            lines = [
                "# HELP fraud_transactions_scored_total Total transactions scored by risk level.",
                "# TYPE fraud_transactions_scored_total counter",
            ]
            for level, count in sorted(self._scored_by_level.items()):
                lines.append(f'fraud_transactions_scored_total{{risk_level="{level}"}} {count}')

            lines.extend(
                [
                    "# HELP fraud_decisions_total Total scoring decisions emitted.",
                    "# TYPE fraud_decisions_total counter",
                ]
            )
            for decision, count in sorted(self._decisions.items()):
                lines.append(f'fraud_decisions_total{{decision="{decision}"}} {count}')

            lines.extend(
                [
                    "# HELP fraud_alerts_created_total Total alerts raised by severity.",
                    "# TYPE fraud_alerts_created_total counter",
                ]
            )
            for level, count in sorted(self._alerts_created.items()):
                lines.append(f'fraud_alerts_created_total{{risk_level="{level}"}} {count}')

            lines.extend(
                [
                    "# HELP fraud_alerts_suppressed_total Duplicate alerts suppressed within cooldown.",
                    "# TYPE fraud_alerts_suppressed_total counter",
                    f"fraud_alerts_suppressed_total {self._alerts_suppressed}",
                    "# HELP fraud_dlq_messages_total Malformed stream messages routed to DLQ.",
                    "# TYPE fraud_dlq_messages_total counter",
                    f"fraud_dlq_messages_total {self._dlq_count}",
                    "# HELP fraud_scoring_latency_ms_sum Cumulative model scoring time in ms.",
                    "# TYPE fraud_scoring_latency_ms_sum counter",
                    f"fraud_scoring_latency_ms_sum {self._scoring_ms_sum:.3f}",
                    "# HELP fraud_scoring_latency_ms_count Number of scored transactions.",
                    "# TYPE fraud_scoring_latency_ms_count counter",
                    f"fraud_scoring_latency_ms_count {self._scoring_ms_count}",
                ]
            )
            return "\n".join(lines) + "\n"
