"""Streaming ingest, mock transaction simulator controls, and live SSE scoring feed."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from app.api.deps import PipelineContainer, get_container
from app.core.security import verify_api_key
from app.models.schemas import (
    SimulatorStartRequest,
    SimulatorStatusResponse,
    StreamPublishResponse,
    TransactionEvent,
)

router = APIRouter(
    prefix="/api/v1/stream",
    tags=["Streaming"],
    dependencies=[Depends(verify_api_key)],
)


@router.post(
    "/publish",
    response_model=StreamPublishResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Publish a transaction onto the streaming broker",
)
async def publish_transaction(
    tx: TransactionEvent,
    container: PipelineContainer = Depends(get_container),
) -> StreamPublishResponse:
    """Enqueue a transaction to `transactions.raw` for asynchronous consumer scoring."""
    await container.broker.publish(
        container.settings.kafka_raw_topic,
        tx.model_dump(mode="json"),
        key=tx.card_id,
    )
    container.metrics.record_published(container.settings.kafka_raw_topic)
    return StreamPublishResponse(
        topic=container.settings.kafka_raw_topic,
        transaction_id=tx.transaction_id,
        broker_backend=container.settings.broker_backend,
    )


@router.post("/simulate", response_model=SimulatorStatusResponse, summary="Start transaction simulator")
async def start_simulator(
    payload: SimulatorStartRequest,
    container: PipelineContainer = Depends(get_container),
) -> SimulatorStatusResponse:
    """Stream mock normal and adversarial transactions through the broker in real time."""
    return await container.simulator.start(
        transactions_per_sec=payload.transactions_per_sec,
        fraud_rate=payload.fraud_rate,
        max_transactions=payload.max_transactions,
    )


@router.post("/stop", response_model=SimulatorStatusResponse, summary="Stop transaction simulator")
async def stop_simulator(
    container: PipelineContainer = Depends(get_container),
) -> SimulatorStatusResponse:
    return await container.simulator.stop()


@router.get("/status", response_model=SimulatorStatusResponse, summary="Get simulator status")
def simulator_status(
    container: PipelineContainer = Depends(get_container),
) -> SimulatorStatusResponse:
    return container.simulator.status()


@router.get("/events", summary="Live SSE feed of scored transactions")
async def stream_scored_events(
    container: PipelineContainer = Depends(get_container),
) -> StreamingResponse:
    return StreamingResponse(
        container.consumer.subscribe_scored_sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
