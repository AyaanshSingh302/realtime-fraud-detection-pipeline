"""Domain exceptions and standardized HTTP status mappings."""

from __future__ import annotations

from typing import Any


class PipelineBaseError(Exception):
    """Base application exception."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class AuthenticationError(PipelineBaseError):
    def __init__(self, message: str = "Missing or invalid API key.") -> None:
        super().__init__(message, status_code=401, error_code="unauthorized")


class AlertNotFoundError(PipelineBaseError):
    def __init__(self, alert_id: str) -> None:
        super().__init__(
            f"Alert '{alert_id}' not found.",
            status_code=404,
            error_code="alert_not_found",
            details={"alert_id": alert_id},
        )


class ModelUnavailableError(PipelineBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, error_code="model_unavailable")


class BrokerError(PipelineBaseError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=503, error_code="broker_error", details=details)
