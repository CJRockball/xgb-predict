"""
Prediction endpoints.
"""

import logging
import time
from typing import Dict, List, Any

from fastapi import APIRouter, Request, HTTPException
from prometheus_client import Counter, Histogram

from app.schemas.request import SinglePredictionRequest, BatchPredictionRequest
from app.schemas.response import SinglePredictionResponse, BatchPredictionResponse, ErrorResponse
from app.api.endpoints.health import increment_prediction_count

router = APIRouter()
logger = logging.getLogger(__name__)

# Prometheus metrics
prediction_counter = Counter(
    name="predictions_total",
    documentation="Total number of predictions served",
    labelnames=["type", "cache_status"],
)

latency_histogram = Histogram(
    name="prediction_latency_seconds",
    documentation="End-to-end latency for prediction endpoints",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

batch_size_histogram = Histogram(
    name="batch_request_size",
    documentation="Distribution of batch sizes received",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
)


@router.post("/single", response_model=SinglePredictionResponse)
async def predict_single(request: Request, prediction_request: SinglePredictionRequest):
    """
    Make a single personality prediction using singleton predictor.
    
    Args:
        request: FastAPI request object
        prediction_request: Single prediction request
    
    Returns:
        Single prediction response
    """
    start_time = time.perf_counter()
    
    try:
        # Get singleton predictor from app state
        if not hasattr(request.app.state, 'predictor'):
            raise HTTPException(status_code=503, detail="Predictor not initialized")
        
        predictor = request.app.state.predictor
        
        if predictor is None:
            raise HTTPException(status_code=503, detail="Predictor not loaded")
        
        # Convert features to dictionary
        features = prediction_request.features.to_dict()
        
        # Try Redis cache first
        cache = getattr(request.app.state, 'redis_cache', None)
        cached_result = None
        cache_hit = False
        
        if cache:
            try:
                cached_result = await cache.get_cached_prediction(features)
                if cached_result:
                    cache_hit = True
                    cached_result['cache_hit'] = True
                    logger.info("Serving prediction from cache")
            except Exception as cache_error:
                logger.warning(f"Cache retrieval failed: {cache_error}")
        
        if cached_result:
            result = cached_result
        else:
            # Make prediction using singleton predictor
            result = predictor.predict_single(features)
            result['cache_hit'] = False
            
            # Cache the result
            if cache:
                try:
                    await cache.set_cached_prediction(features, result, ttl=1800)
                except Exception as cache_error:
                    logger.warning(f"Cache storage failed: {cache_error}")
        
        # Increment prediction counter
        increment_prediction_count()
        
        # Record metrics
        cache_status = "hit" if cache_hit else "miss"
        prediction_counter.labels("single", cache_status).inc()
        latency_histogram.observe(time.perf_counter() - start_time)
        
        return SinglePredictionResponse(
            success=True,
            result=result,
            message="Prediction completed successfully"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Single prediction failed: {str(e)}")
        prediction_counter.labels("single", "error").inc()
        raise HTTPException(
            status_code=500, 
            detail=f"Prediction failed: {str(e)}"
        )


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: Request, prediction_request: BatchPredictionRequest):
    """
    Make batch personality predictions using singleton predictor.
    
    Args:
        request: FastAPI request object
        prediction_request: Batch prediction request
    
    Returns:
        Batch prediction response
    """
    start_time = time.perf_counter()
    
    try:
        # Get singleton predictor from app state
        if not hasattr(request.app.state, 'predictor'):
            raise HTTPException(status_code=503, detail="Predictor not initialized")
        
        predictor = request.app.state.predictor
        
        if predictor is None:
            raise HTTPException(status_code=503, detail="Predictor not loaded")
        
        # Convert features to list of dictionaries
        features_list = [features.to_dict() for features in prediction_request.features]
        
        # Enhanced batch processing with individual caching
        cache = getattr(request.app.state, 'redis_cache', None)
        batch_size = len(features_list)
        batch_size_histogram.observe(batch_size)
        
        results = []
        cache_hits = 0
        
        for features in features_list:
            # Check cache for each individual prediction
            cached_result = None
            
            if cache:
                try:
                    cached_result = await cache.get_cached_prediction(features)
                    if cached_result:
                        cached_result['cache_hit'] = True
                        cache_hits += 1
                except Exception as cache_error:
                    logger.warning(f"Cache retrieval failed: {cache_error}")
            
            if cached_result:
                results.append(cached_result)
            else:
                # Make prediction and cache it
                result = predictor.predict_single(features)
                result['cache_hit'] = False
                
                if cache:
                    try:
                        await cache.set_cached_prediction(features, result, ttl=1800)
                    except Exception as cache_error:
                        logger.warning(f"Cache storage failed: {cache_error}")
                
                results.append(result)
        
        # Increment prediction counter
        for _ in results:
            increment_prediction_count()
        
        # Record metrics
        prediction_counter.labels("batch", "mixed").inc()
        latency_histogram.observe(time.perf_counter() - start_time)
        
        return BatchPredictionResponse(
            success=True,
            results=results,
            count=len(results),
            cache_stats={
                "total_predictions": batch_size,
                "cache_hits": cache_hits,
                "cache_hit_rate": (cache_hits / batch_size) * 100 if batch_size else 0
            },
            message="Batch prediction completed successfully"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        prediction_counter.labels("batch", "error").inc()
        raise HTTPException(
            status_code=500, 
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.get("/example")
async def get_example():
    """
    Get example request format.
    
    Returns:
        Example request format
    """
    return {
        "single_prediction_example": {
            "features": {
                "time_spent_alone": 5.0,
                "stage_fear": "No",
                "social_event_attendance": 7.0,
                "going_outside": 6.0,
                "drained_after_socializing": "Yes",
                "friends_circle_size": 8.0,
                "post_frequency": 4.0
            }
        },
        "batch_prediction_example": {
            "features": [
                {
                    "time_spent_alone": 5.0,
                    "stage_fear": "No",
                    "social_event_attendance": 7.0,
                    "going_outside": 6.0,
                    "drained_after_socializing": "Yes",
                    "friends_circle_size": 8.0,
                    "post_frequency": 4.0
                },
                {
                    "time_spent_alone": 2.0,
                    "stage_fear": "Yes",
                    "social_event_attendance": 3.0,
                    "going_outside": 2.0,
                    "drained_after_socializing": "No",
                    "friends_circle_size": 12.0,
                    "post_frequency": 8.0
                }
            ]
        }
    }
