"""FastAPI application factory, lifespan wiring, middleware, and exception handlers."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import PipelineContainer
from app.api.v1 import alerts, health, scoring, stream
from app.core.config import Settings, get_settings
from app.core.exceptions import PipelineBaseError
from app.core.logging import configure_logging, correlation_id_ctx
from app.models.schemas import ErrorResponse

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and configure the Real-Time Fraud Detection FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level, resolved_settings.log_format)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container = PipelineContainer.create(resolved_settings, http_transport=http_transport)
        application.state.container = container
        await container.start()
        logger.info(
            "Fraud detection pipeline started",
            extra={
                "app_env": resolved_settings.app_env,
                "broker_backend": resolved_settings.broker_backend,
                "model_version": container.scorer.model_version,
            },
        )
        try:
            yield
        finally:
            await container.stop()
            logger.info("Fraud detection pipeline stopped")

    app = FastAPI(
        title="Real-Time Fraud & Anomaly Detection Pipeline",
        version=resolved_settings.app_version,
        description=(
            "Real-time financial transaction streaming pipeline powered by Kafka/in-memory topics, "
            "Scikit-learn (HistGradientBoosting + IsolationForest), stateful velocity/geo features, "
            "and automated signed webhook + SSE alerting."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        corr_id = request.headers.get("X-Correlation-ID") or request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.correlation_id = corr_id
        token = correlation_id_ctx.set(corr_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            correlation_id_ctx.reset(token)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Correlation-ID"] = corr_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @app.exception_handler(PipelineBaseError)
    async def handle_domain_error(request: Request, exc: PipelineBaseError) -> JSONResponse:
        corr_id = getattr(request.state, "correlation_id", correlation_id_ctx.get("-"))
        payload = ErrorResponse(
            correlation_id=corr_id,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        corr_id = getattr(request.state, "correlation_id", correlation_id_ctx.get("-"))
        payload = ErrorResponse(
            correlation_id=corr_id,
            error_code="request_validation_error",
            message="Request validation failed.",
            details={"errors": exc.errors()},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        corr_id = getattr(request.state, "correlation_id", correlation_id_ctx.get("-"))
        logger.exception("Unhandled exception", extra={"correlation_id": corr_id})
        payload = ErrorResponse(
            correlation_id=corr_id,
            error_code="internal_server_error",
            message="An unexpected internal error occurred.",
            details={"error_type": type(exc).__name__} if resolved_settings.app_env != "production" else {},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(health.router)
    app.include_router(scoring.router)
    app.include_router(stream.router)
    app.include_router(alerts.router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "docs": "/docs",
            "health": "/health/ready",
        }

    return app


app = create_app()
