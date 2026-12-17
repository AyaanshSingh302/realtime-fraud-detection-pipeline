"""Synchronous & batch transaction scoring, model evaluation, and retraining endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.deps import PipelineContainer, get_container
from app.core.security import verify_api_key
from app.models.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    ModelEvaluationMetrics,
    ScoringResult,
    TransactionEvent,
)

router = APIRouter(
    prefix="/api/v1",
    tags=["Scoring & Model"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/score", response_model=ScoringResult, summary="Score a single transaction in real time")
async def score_transaction(
    tx: TransactionEvent,
    container: PipelineContainer = Depends(get_container),
) -> ScoringResult:
    """Extract streaming velocity/geo features, score with Scikit-learn ensemble, and trigger alerts."""
    result = container.scorer.score_transaction(tx, record_history=True)
    await container.alert_dispatcher.dispatch_if_flagged(result, tx)
    container.store.save_scored_transaction(result)
    container.metrics.record_scored(
        risk_level=result.risk_level,
        decision=result.decision,
        risk_score=result.risk_score,
        latency_ms=result.scoring_latency_ms,
    )
    return result


@router.post("/score/batch", response_model=BatchScoreResponse, summary="Score a batch of transactions")
async def score_batch(
    payload: BatchScoreRequest,
    container: PipelineContainer = Depends(get_container),
) -> BatchScoreResponse:
    """Score multiple transactions sequentially in timestamp/order preserving sliding windows."""
    results: list[ScoringResult] = []
    for tx in payload.transactions:
        res = container.scorer.score_transaction(tx, record_history=True)
        await container.alert_dispatcher.dispatch_if_flagged(res, tx)
        container.store.save_scored_transaction(res)
        container.metrics.record_scored(
            risk_level=res.risk_level,
            decision=res.decision,
            risk_score=res.risk_score,
            latency_ms=res.scoring_latency_ms,
        )
        results.append(res)

    flagged = sum(1 for r in results if r.risk_level in ("HIGH", "CRITICAL"))
    return BatchScoreResponse(total=len(results), flagged_count=flagged, results=results)


@router.get(
    "/transactions/recent",
    response_model=list[ScoringResult],
    summary="List recent scored transactions",
)
def recent_scored_transactions(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    container: PipelineContainer = Depends(get_container),
) -> list[ScoringResult]:
    return container.store.list_recent_scored(limit=limit)


@router.get("/model/metrics", response_model=ModelEvaluationMetrics, summary="Get ML model metrics")
def model_metrics(container: PipelineContainer = Depends(get_container)) -> ModelEvaluationMetrics:
    return container.scorer.get_metrics()


@router.post("/model/retrain", response_model=ModelEvaluationMetrics, summary="Retrain model bundle")
def retrain_model(
    n_samples: Annotated[int | None, Query(ge=500, le=100000)] = None,
    container: PipelineContainer = Depends(get_container),
) -> ModelEvaluationMetrics:
    return container.scorer.retrain(n_samples=n_samples)
