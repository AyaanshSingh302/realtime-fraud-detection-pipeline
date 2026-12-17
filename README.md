# Real-Time Fraud & Anomaly Detection Pipeline

A production-ready **real-time financial transaction streaming, ML scoring, and automated alerting pipeline** built with **Apache Kafka** (`aiokafka` + zero-infra in-memory mode), **Scikit-learn** (`HistGradientBoostingClassifier` + `IsolationForest`), **FastAPI**, and **SQLite (WAL)**.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Core Technologies Used](#core-technologies-used)
- [Capabilities](#capabilities)
- [Project Structure](#project-structure)
- [Installation Steps](#installation-steps)
- [Configuration](#configuration)
- [API Reference & Examples](#api-reference--examples)
- [Real-Time Feature Store & ML Scoring](#real-time-feature-store--ml-scoring)
- [Automated Alerting, Deduplication & Webhooks](#automated-alerting-deduplication--webhooks)
- [Testing & Verification](#testing--verification)

---

## Architecture Overview

```mermaid
flowchart LR
    SIM["Mock Transaction Streamer / Producer"] --> RAW[("Kafka Topic: transactions.raw")]
    RAW --> CON["FraudStreamConsumer (Async Worker)"]
    RAW -- Malformed Schema --> DLQ[("Kafka Topic: transactions.dlq")]
    CON --> FS["VelocityFeatureStore (1m/1h Sliding Windows + Haversine)"]
    FS --> ML["Scikit-learn Hybrid Scorer (HistGBDT + IsolationForest + Rules)"]
    ML --> SCORED[("Kafka Topic: transactions.scored")]
    ML --> DB[("SQLite WAL Store")]
    ML -- "risk_level in {HIGH, CRITICAL}" --> ALERT["AlertDispatcher (Cooldown Dedup + HMAC)"]
    ALERT --> ALERTS_TOPIC[("Kafka Topic: alerts.fraud")]
    ALERT --> WEBHOOK["Signed Async Webhooks"]
    ALERT --> SSE["Live SSE Streams (/alerts/stream & /stream/events)"]
```

---

## Core Technologies Used

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Streaming Broker** | **Apache Kafka 3.9 (KRaft)** + `aiokafka` | Partitioned real-time transaction ingestion (`transactions.raw`), scored output (`transactions.scored`), alerts (`alerts.fraud`), and dead-letter queue (`transactions.dlq`), plus an in-process `memory` broker for zero-infra local dev/testing |
| **ML & Anomaly Engine** | **Scikit-learn** (`HistGradientBoostingClassifier` + `IsolationForest`) + `joblib` | Supervised classification of known fraud patterns combined with unsupervised anomaly detection for unseen outliers, calibrated and persisted as a versioned bundle |
| **Feature Engineering** | **Stateful Sliding-Window Feature Store** | Real-time per-card velocity (`tx_count_1m`, `tx_count_1h`), Welford per-user spend baselines (`amount_zscore`, `amount_to_user_avg_ratio`), and Haversine geospatial velocity (`travel_speed_kmh`) |
| **Serving API** | **FastAPI** + **Uvicorn** | Synchronous/batch REST scoring, async broker ingestion, simulator control, alert triage APIs, and Server-Sent Events (SSE) streams |
| **Alert Delivery** | **httpx** + **HMAC-SHA256** + **SQLite WAL** | Persistent alert audit log, per-card cooldown deduplication, retry-enabled signed webhooks, and live SSE dashboards |
| **Observability** | **Structured JSON Logging** + **Prometheus `/metrics`** | Correlation IDs (`X-Correlation-ID`), scoring latency tracking, risk-tier counters, and DLQ telemetry |

---

## Capabilities

1. **Real-Time Dual-Backend Event Streaming**
   - Consumes financial transaction events from **Apache Kafka** (`BROKER_BACKEND=kafka`) or the zero-dependency in-process topic broker (`BROKER_BACKEND=memory`).
   - Isolates malformed or schema-invalid messages into a **Dead-Letter Queue (`transactions.dlq`)** without interrupting stream consumption.
   - Built-in **Mock Financial Transaction Simulator** (`POST /api/v1/stream/simulate` and `scripts/producer.py`) generating realistic customer personas alongside injectable fraud scenarios (`impossible_travel`, `card_testing`, `account_takeover`).

2. **Hybrid ML + Unsupervised Anomaly Scoring**
   - Combines supervised **HistGradientBoostingClassifier** probabilities with an **IsolationForest** trained strictly on legitimate transactions to catch zero-day anomalies.
   - Applies deterministic domain guardrails (`IMPOSSIBLE_TRAVEL_VELOCITY`, `RAPID_CARD_TESTING_BURST`, `EXTREME_AMOUNT_SPIKE`, `NEW_DEVICE_FOREIGN_HIGH_RISK_MCC`, `HIGH_ISOLATION_ANOMALY`).
   - Returns **explainable feature contributions** (`top_drivers`) and action decisions (`APPROVE`, `MONITOR`, `FLAG_REVIEW`, `BLOCK_AND_ALERT`) in single-digit milliseconds.
   - Protects user spend baselines against adversarial poisoning by updating Welford running averages only on `APPROVE` decisions.

3. **Automated Alerting, Deduplication & Signed Webhooks**
   - Raises persisted alerts automatically when `risk_level` is `HIGH` or `CRITICAL`.
   - Suppresses duplicate alert storms on the same `card_id` within `ALERT_COOLDOWN_SECONDS` while incrementing `suppressed_duplicates`.
   - Delivers payloads to configured `ALERT_WEBHOOK_URLS` with exponential-backoff retries and `X-Fraud-Signature: sha256=<hmac>` headers.
   - Provides analyst triage endpoints (`GET /api/v1/alerts`, `PATCH /api/v1/alerts/{alert_id}`) and live SSE streams (`/api/v1/alerts/stream`, `/api/v1/stream/events`).

---

## Project Structure

```text
realtime-fraud-detection-pipeline/
├── .env.example
├── .gitignore
├── Dockerfile
├── Makefile
├── README.md
├── docker-compose.yml              # Apache Kafka (KRaft) + FastAPI scoring API + optional producer
├── pyproject.toml
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app factory, lifespan, correlation middleware
│   ├── api/
│   │   ├── __init__.py
│   │   ├── deps.py                 # PipelineContainer & DI wiring
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── alerts.py           # Alert listing, triage workflow, live SSE alert stream
│   │       ├── health.py           # /health/live, /health/ready, /metrics, /api/v1/stats
│   │       ├── scoring.py          # /score, /score/batch, /model/metrics, /model/retrain
│   │       └── stream.py           # /stream/publish, /stream/simulate, /stream/events (SSE)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py               # Typed Pydantic BaseSettings configuration
│   │   ├── exceptions.py           # Standardized error responses
│   │   ├── logging.py              # JSON/console logging with X-Correlation-ID
│   │   ├── metrics.py              # PipelineMetrics + Prometheus exposition
│   │   └── security.py             # Constant-time optional API key auth
│   ├── db/
│   │   ├── __init__.py
│   │   └── store.py                # SQLite WAL alerts & scored transactions store
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── features.py             # Sliding-window velocity, Welford & Haversine feature store
│   │   ├── scorer.py               # Hybrid ensemble scorer, guardrails & feature attributions
│   │   └── trainer.py              # Synthetic dataset generator, GBDT + IsolationForest trainer
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py              # Pydantic v2 event, feature, scoring & alert contracts
│   ├── services/
│   │   ├── __init__.py
│   │   └── alerting.py             # Cooldown deduplication, signed webhooks, SSE broadcast
│   └── streaming/
│       ├── __init__.py
│       ├── broker.py               # EventBroker protocol, KafkaStreamBroker, InMemoryStreamBroker
│       ├── consumer.py             # Async FraudStreamConsumer worker + DLQ handling
│       └── simulator.py            # Mock financial transaction stream generator
├── scripts/
│   ├── demo_e2e.py                 # End-to-end streaming, scoring, alerting & webhook demo
│   ├── producer.py                 # CLI producer for Kafka (`--mode kafka`) or REST (`--mode http`)
│   └── train_model.py              # Offline model training & evaluation script
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_health_and_auth.py
    ├── test_ml_and_features.py
    └── test_streaming_and_alerts.py
```

---

## Installation Steps

### Option 1: Local Python Setup (Zero External Broker Required)

```bash
cd realtime-fraud-detection-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Train and inspect the Scikit-learn model bundle (also auto-trains on first startup if omitted)
python scripts/train_model.py

# Start the FastAPI server + async stream consumer (uses BROKER_BACKEND=memory by default)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open interactive Swagger docs at `http://localhost:8000/docs`.

### Option 2: Docker Compose with Apache Kafka (KRaft)

```bash
cp .env.example .env

# Start Apache Kafka and the FastAPI scoring + alerting pipeline
docker compose up --build -d

# Optionally start the standalone Kafka mock transaction producer container
docker compose --profile demo up fraud-producer
```

---

## Configuration

Configured via environment variables or `.env` (see [.env.example](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/realtime-fraud-detection-pipeline/.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BROKER_BACKEND` | `memory` | `memory` (in-process async broker) or `kafka` (Apache Kafka via `aiokafka`) |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka bootstrap address when `BROKER_BACKEND=kafka` |
| `KAFKA_RAW_TOPIC` | `transactions.raw` | Inbound raw transaction topic |
| `KAFKA_SCORED_TOPIC` | `transactions.scored` | Enriched scoring result topic |
| `KAFKA_ALERT_TOPIC` | `alerts.fraud` | Downstream fraud alert topic |
| `KAFKA_DLQ_TOPIC` | `transactions.dlq` | Dead-letter topic for malformed events |
| `HIGH_RISK_THRESHOLD` | `0.70` | Risk score threshold triggering `HIGH` / `FLAG_REVIEW` alerts |
| `CRITICAL_RISK_THRESHOLD` | `0.85` | Risk score threshold triggering `CRITICAL` / `BLOCK_AND_ALERT` alerts |
| `IMPOSSIBLE_TRAVEL_KMH` | `900.0` | Geospatial speed guardrail threshold (km/h) |
| `VELOCITY_BURST_COUNT_1M` | `5` | 1-minute card transaction velocity burst guardrail |
| `ALERT_COOLDOWN_SECONDS` | `30` | Per-card cooldown suppressing duplicate alerts |
| `ALERT_WEBHOOK_URLS` | `""` | Comma-separated webhook endpoints receiving signed JSON alerts |
| `ALERT_WEBHOOK_SECRET` | `dev-webhook-hmac-secret` | Shared secret used to compute `X-Fraud-Signature` |
| `API_KEYS` | `""` | Optional comma-separated API keys (`X-API-Key` / `Bearer`) |

---

## API Reference & Examples

### Endpoints Summary

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health/live` | Liveness probe |
| `GET` | `/health/ready` | Readiness check (model, broker, SQLite, consumer) |
| `GET` | `/metrics` | Prometheus metrics exposition |
| `GET` | `/api/v1/stats` | Throughput, risk tier breakdown, alert & DLQ counters |
| `POST` | `/api/v1/score` | Score a single transaction synchronously in real time |
| `POST` | `/api/v1/score/batch` | Score a batch of transactions sequentially |
| `GET` | `/api/v1/transactions/recent` | Recent scored transaction summaries |
| `GET` | `/api/v1/model/metrics` | Evaluation metrics of the loaded Scikit-learn bundle |
| `POST` | `/api/v1/model/retrain` | Retrain and hot-reload the model bundle |
| `POST` | `/api/v1/stream/publish` | Enqueue a transaction onto `transactions.raw` |
| `POST` | `/api/v1/stream/simulate` | Start live mock transaction streaming |
| `POST` | `/api/v1/stream/stop` | Stop the simulator |
| `GET` | `/api/v1/stream/events` | SSE feed of live scored transactions |
| `GET` | `/api/v1/alerts` | List persisted fraud alerts |
| `GET` | `/api/v1/alerts/stream` | SSE feed of live fraud alerts |
| `PATCH` | `/api/v1/alerts/{alert_id}` | Update triage status (`OPEN`, `ACKNOWLEDGED`, `RESOLVED`, `FALSE_POSITIVE`) |

### `curl` Quickstart

#### Start Real-Time Simulated Transaction Stream

```bash
curl -X POST http://localhost:8000/api/v1/stream/simulate \
  -H "Content-Type: application/json" \
  -d '{"transactions_per_sec": 10, "fraud_rate": 0.20, "max_transactions": 50}'
```

#### Inspect Triggered Fraud Alerts & Operational Telemetry

```bash
curl -s http://localhost:8000/api/v1/alerts | python3 -m json.tool
curl -s http://localhost:8000/api/v1/stats | python3 -m json.tool
```

#### Subscribe to Live Alert Stream (SSE)

```bash
curl -N http://localhost:8000/api/v1/alerts/stream
```

---

## Real-Time Feature Store & ML Scoring

Each transaction is transformed into 16 streaming features (`app/ml/features.py`) prior to scoring:
- **Velocity & Frequency**: `tx_count_1m`, `tx_count_1h`, `amount_sum_1h`, `time_since_last_tx_sec`, `distinct_merchants_1h`, `distinct_countries_1h`
- **Spend Baseline Deviations**: `amount_log`, `amount_to_user_avg_ratio`, `amount_zscore` (via Welford online mean/variance)
- **Geospatial Travel**: `distance_from_prev_km`, `travel_speed_kmh` (Haversine velocity between consecutive card events)
- **Contextual Risk Flags**: `is_foreign_country`, `is_high_risk_mcc`, `is_night_hour`, `is_new_device`, `card_not_present`

The scorer (`app/ml/scorer.py`) blends `HistGradientBoostingClassifier` fraud probability (`0.70`) and `IsolationForest` anomaly score (`0.30`), enforces hard risk floors for extreme domain rules, and computes top contributing reason codes.

---

## Automated Alerting, Deduplication & Webhooks

When a transaction scores `HIGH` or `CRITICAL`:
1. `AlertDispatcher` checks SQLite for an active (`OPEN`/`ACKNOWLEDGED`) alert on the same `card_id` within `ALERT_COOLDOWN_SECONDS`.
2. Duplicate events within the cooldown window increment `suppressed_duplicates` on the existing alert without re-paging webhooks.
3. New alerts are persisted to SQLite, published to `alerts.fraud`, pushed to live SSE subscribers, and POSTed to `ALERT_WEBHOOK_URLS` with `X-Fraud-Signature: sha256=<HMAC>`.

---

## Testing & Verification

```bash
# Run unit & integration test suite
pytest -v

# Run standalone streaming, scoring, DLQ & webhook verification script
python scripts/demo_e2e.py
```
