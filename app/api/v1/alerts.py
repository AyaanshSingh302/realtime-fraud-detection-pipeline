"""Automated fraud alert inspection, status workflow, and live SSE alert stream."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from app.api.deps import PipelineContainer, get_container
from app.core.exceptions import AlertNotFoundError
from app.core.security import verify_api_key
from app.models.schemas import (
    AlertListResponse,
    AlertRecord,
    AlertStatus,
    AlertStatusUpdateRequest,
    RiskLevel,
)

router = APIRouter(
    prefix="/api/v1/alerts",
    tags=["Alerts"],
    dependencies=[Depends(verify_api_key)],
)


@router.get("", response_model=AlertListResponse, summary="List fraud alerts")
def list_alerts(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: AlertStatus | None = None,
    risk_level: RiskLevel | None = None,
    card_id: str | None = None,
    container: PipelineContainer = Depends(get_container),
) -> AlertListResponse:
    alerts, total = container.store.list_alerts(
        limit=limit,
        offset=offset,
        status=status,
        risk_level=risk_level,
        card_id=card_id,
    )
    return AlertListResponse(total=total, limit=limit, offset=offset, alerts=alerts)


@router.get("/stream", summary="Live SSE stream of triggered fraud alerts")
async def stream_alerts(
    container: PipelineContainer = Depends(get_container),
) -> StreamingResponse:
    return StreamingResponse(
        container.alert_dispatcher.subscribe_sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{alert_id}", response_model=AlertRecord, summary="Get alert details")
def get_alert(
    alert_id: str,
    container: PipelineContainer = Depends(get_container),
) -> AlertRecord:
    alert = container.store.get_alert(alert_id)
    if alert is None:
        raise AlertNotFoundError(alert_id)
    return alert


@router.patch("/{alert_id}", response_model=AlertRecord, summary="Update alert triage status")
def update_alert_status(
    alert_id: str,
    payload: AlertStatusUpdateRequest,
    container: PipelineContainer = Depends(get_container),
) -> AlertRecord:
    updated = container.alert_dispatcher.update_status(alert_id, payload.status)
    if updated is None:
        raise AlertNotFoundError(alert_id)
    return updated
