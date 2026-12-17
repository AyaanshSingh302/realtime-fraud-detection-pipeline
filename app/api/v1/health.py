"""Health checks, readiness probe, operational stats, and Prometheus metrics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import PlainTextResponse

from app.api.deps import PipelineContainer, get_container
from app.core.security import verify_api_key
from app.models.schemas import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Observability"])


@router.get("/health/live", response_model=HealthResponse, summary="Liveness probe")
def liveness(container: PipelineContainer = Depends(get_container)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        environment=container.settings.app_env,
    )


@router.get("/health/ready", response_model=ReadinessResponse, summary="Readiness probe")
def readiness(
    response: Response,
    container: PipelineContainer = Depends(get_container),
) -> ReadinessResponse:
    db_ok = container.store.ping()
    broker_ok = container.broker.is_ready()
    model_ok = bool(container.scorer.model_version)
    consumer_ok = container.consumer.is_running if container.settings.stream_consumer_enabled else True

    ready = db_ok and broker_ok and model_ok and consumer_ok
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if ready else "degraded",
        model_loaded=model_ok,
        broker_ready=broker_ok,
        database_ok=db_ok,
        consumer_running=container.consumer.is_running,
        broker_backend=container.settings.broker_backend,
        model_version=container.scorer.model_version,
        open_alerts=container.store.count_open_alerts() if db_ok else 0,
    )


@router.get("/metrics", response_class=PlainTextResponse, summary="Prometheus metrics")
def prometheus_metrics(container: PipelineContainer = Depends(get_container)) -> PlainTextResponse:
    return PlainTextResponse(
        content=container.metrics.to_prometheus_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/api/v1/stats",
    dependencies=[Depends(verify_api_key)],
    summary="Pipeline operational telemetry",
)
def operational_stats(container: PipelineContainer = Depends(get_container)) -> dict[str, object]:
    return {
        "broker_backend": container.settings.broker_backend,
        "consumer_running": container.consumer.is_running,
        "open_alerts": container.store.count_open_alerts(),
        "simulator": container.simulator.status().model_dump(),
        "metrics": container.metrics.snapshot(),
    }
