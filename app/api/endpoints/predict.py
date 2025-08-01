"""
REST end-points  /predict/single   and  /predict/batch  re-implemented to use
the central prediction_service and produce a single Prometheus counter
shared with the GUI layer.
"""

from __future__ import annotations

import logging
import time
from typing import List, Dict

from fastapi import APIRouter, HTTPException, Request, status
from prometheus_client import Histogram

from app.schemas.request import SinglePredictionRequest, BatchPredictionRequest
from app.schemas.response import (
    SinglePredictionResponse,
    BatchPredictionResponse,
)
from app.services.prediction_service import predict as predict_service

router = APIRouter()
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Additional latency histogram (optional – one family for both routes)        #
# --------------------------------------------------------------------------- #
_latency_histogram = Histogram(
    "prediction_latency_seconds",
    "End-to-end latency for prediction service",
    labelnames=["route"],  # single | batch
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)


# --------------------------------------------------------------------------- #
# /predict/single                                                             #
# --------------------------------------------------------------------------- #
@router.post(
    "/single",
    response_model=SinglePredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict personality for a single observation",
)
async def predict_single(
    body: SinglePredictionRequest,
    request: Request,
) -> SinglePredictionResponse:
    """
    Thin wrapper around the shared prediction_service.
    """
    start = time.perf_counter()

    try:
        predictor = request.app.state.predictor
        redis_cache = getattr(request.app.state, "redis_cache", None)

        features: Dict = body.features.to_dict()

        result = await predict_service(
            features=features,
            predictor=predictor,
            redis_cache=redis_cache,
            source="api",
        )

        elapsed = time.perf_counter() - start
        _latency_histogram.labels("single").observe(elapsed)

        return SinglePredictionResponse(
            success=True,
            result=result,
            message="Prediction completed successfully",
        )

    except Exception as exc:  # pragma: no cover
        logger.exception("Single prediction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc


# --------------------------------------------------------------------------- #
# /predict/batch                                                              #
# --------------------------------------------------------------------------- #
@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict personality for a batch of observations",
)
async def predict_batch(
    body: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """
    Batch predictions using the same central service.  Each row is cached
    individually so partial hits are possible.
    """
    overall_start = time.perf_counter()

    try:
        predictor = request.app.state.predictor
        redis_cache = getattr(request.app.state, "redis_cache", None)

        results: List[Dict] = []
        hits = 0

        for features_model in body.features:
            features = features_model.to_dict()

            result = await predict_service(
                features=features,
                predictor=predictor,
                redis_cache=redis_cache,
                source="batch",
            )

            if result.get("cache_hit"):
                hits += 1
            results.append(result)

        elapsed = time.perf_counter() - overall_start
        _latency_histogram.labels("batch").observe(elapsed)

        hit_rate = hits / len(results) * 100 if results else 0.0

        return BatchPredictionResponse(
            success=True,
            results=results,
            count=len(results),
            cache_stats={
                "total_predictions": len(results),
                "cache_hits": hits,
                "cache_hit_rate": round(hit_rate, 2),
            },
            message="Batch prediction completed successfully",
        )

    except Exception as exc:  # pragma: no cover
        logger.exception("Batch prediction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {exc}",
        ) from exc
