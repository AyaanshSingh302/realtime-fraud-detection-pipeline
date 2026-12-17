"""Thread-safe SQLite WAL repository for fraud alerts and scored transaction history."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any

from app.models.schemas import AlertRecord, AlertStatus, ScoringResult


class FraudStore:
    """Persists automated fraud alerts and recent scored transaction records."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._lock = RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    card_id TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    suppressed_duplicates INTEGER NOT NULL DEFAULT 0,
                    webhook_delivered INTEGER NOT NULL DEFAULT 0,
                    webhook_attempts INTEGER NOT NULL DEFAULT 0,
                    transaction_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_card_created ON alerts (card_id, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_status_created ON alerts (status, created_at DESC);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scored_transactions (
                    transaction_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    card_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT NOT NULL,
                    merchant_category TEXT NOT NULL,
                    country TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    alert_id TEXT,
                    payload_json TEXT NOT NULL,
                    scored_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_scored_at ON scored_transactions (scored_at DESC);"
            )
            self._conn.commit()

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
        return AlertRecord(
            alert_id=row["alert_id"],
            transaction_id=row["transaction_id"],
            user_id=row["user_id"],
            card_id=row["card_id"],
            risk_score=float(row["risk_score"]),
            risk_level=row["risk_level"],
            decision=row["decision"],
            reason_codes=json.loads(row["reason_codes_json"]),
            summary=row["summary"],
            status=row["status"],
            suppressed_duplicates=int(row["suppressed_duplicates"]),
            webhook_delivered=bool(row["webhook_delivered"]),
            webhook_attempts=int(row["webhook_attempts"]),
            transaction_snapshot=json.loads(row["transaction_snapshot_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def save_alert(self, alert: AlertRecord) -> AlertRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, transaction_id, user_id, card_id,
                    risk_score, risk_level, decision, reason_codes_json,
                    summary, status, suppressed_duplicates, webhook_delivered,
                    webhook_attempts, transaction_snapshot_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    status = excluded.status,
                    suppressed_duplicates = excluded.suppressed_duplicates,
                    webhook_delivered = excluded.webhook_delivered,
                    webhook_attempts = excluded.webhook_attempts,
                    updated_at = excluded.updated_at;
                """,
                (
                    alert.alert_id,
                    alert.transaction_id,
                    alert.user_id,
                    alert.card_id,
                    alert.risk_score,
                    alert.risk_level,
                    alert.decision,
                    json.dumps(alert.reason_codes),
                    alert.summary,
                    alert.status,
                    alert.suppressed_duplicates,
                    int(alert.webhook_delivered),
                    alert.webhook_attempts,
                    json.dumps(alert.transaction_snapshot, default=str),
                    alert.created_at.isoformat(),
                    alert.updated_at.isoformat(),
                ),
            )
            self._conn.commit()
        return alert

    def get_recent_alert_for_card(self, card_id: str, *, within_seconds: int) -> AlertRecord | None:
        if within_seconds <= 0:
            return None
        cutoff = (datetime.now(UTC) - timedelta(seconds=within_seconds)).isoformat()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM alerts
                WHERE card_id = ? AND status IN ('OPEN', 'ACKNOWLEDGED') AND created_at >= ?
                ORDER BY created_at DESC LIMIT 1;
                """,
                (card_id, cutoff),
            ).fetchone()
            return self._row_to_alert(row) if row else None

    def increment_suppressed(self, alert_id: str) -> AlertRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                UPDATE alerts
                SET suppressed_duplicates = suppressed_duplicates + 1, updated_at = ?
                WHERE alert_id = ?;
                """,
                (now, alert_id),
            )
            self._conn.commit()
        return self.get_alert(alert_id)

    def update_webhook_status(
        self,
        alert_id: str,
        *,
        delivered: bool,
        attempts: int,
    ) -> AlertRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                UPDATE alerts
                SET webhook_delivered = ?, webhook_attempts = ?, updated_at = ?
                WHERE alert_id = ?;
                """,
                (int(delivered), attempts, now, alert_id),
            )
            self._conn.commit()
        return self.get_alert(alert_id)

    def update_alert_status(self, alert_id: str, status: AlertStatus) -> AlertRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE alerts SET status = ?, updated_at = ? WHERE alert_id = ?;",
                (status, now, alert_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_alert(alert_id)

    def get_alert(self, alert_id: str) -> AlertRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?;",
                (alert_id,),
            ).fetchone()
            return self._row_to_alert(row) if row else None

    def list_alerts(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: AlertStatus | None = None,
        risk_level: str | None = None,
        card_id: str | None = None,
    ) -> tuple[list[AlertRecord], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if risk_level:
            clauses.append("risk_level = ?")
            params.append(risk_level)
        if card_id:
            clauses.append("card_id = ?")
            params.append(card_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            cnt_row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM alerts {where_sql};",
                params,
            ).fetchone()
            total = int(cnt_row["cnt"]) if cnt_row else 0
            rows = self._conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?;",
                [*params, limit, offset],
            ).fetchall()
            return [self._row_to_alert(r) for r in rows], total

    def count_open_alerts(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM alerts WHERE status = 'OPEN';"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def save_scored_transaction(self, result: ScoringResult) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO scored_transactions (
                    transaction_id, user_id, card_id, amount, currency,
                    merchant_category, country, risk_score, risk_level,
                    decision, alert_id, payload_json, scored_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    result.transaction_id,
                    result.user_id,
                    result.card_id,
                    result.amount,
                    result.currency,
                    result.merchant_category,
                    result.country,
                    result.risk_score,
                    result.risk_level,
                    result.decision,
                    result.alert_id,
                    result.model_dump_json(),
                    now,
                ),
            )
            self._conn.commit()

    def list_recent_scored(self, *, limit: int = 50) -> list[ScoringResult]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM scored_transactions ORDER BY scored_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            return [ScoringResult.model_validate_json(row["payload_json"]) for row in rows]

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            self._conn.close()
