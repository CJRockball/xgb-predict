"""
Centralised prediction and caching service shared by both REST and GUI
end-points.  Import this module in *predict.py* and *gui.py* instead of
duplicating Redis-and-model logic everywhere.
"""

from __future__ import annotations

from typing import Dict, Any, Optional
from prometheus_client import Counter

__all__ = ["predict"]

# --------------------------------------------------------------------------- #
# Prometheus – single counter shared by REST   /predict/*   and GUI  /gui     #
# --------------------------------------------------------------------------- #
_prediction_counter = Counter(
    "predictions_total",
    "Total number of predictions served",
    labelnames=["source", "cache_status"],  # source = api | batch | gui
)


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #
async def predict(
    *,
    features: Dict[str, Any],
    predictor,
    redis_cache: Optional[object] = None,
    source: str = "api",
) -> Dict[str, Any]:
    """
    Perform a single prediction with optional Redis caching and Prometheus
    bookkeeping.

    Parameters
    ----------
    features     : model-ready feature dict (column names already correct)
    predictor    : singleton PersonalityPredictor with `.predict_single()`
    redis_cache  : RedisCache instance with get_cached_prediction / set_cached_prediction
    source       : 'api' | 'batch' | 'gui' – passed to Prometheus labels

    Returns
    -------
    result dict that always contains key ``cache_hit`` (bool)
    """

    # 1) Try Redis first
    if redis_cache:
        cached = await redis_cache.get_cached_prediction(features)
        if cached:
            cached["cache_hit"] = True
            _prediction_counter.labels(source, "hit").inc()
            return cached

    # 2) Run the model
    result = predictor.predict_single(features)
    result["cache_hit"] = False

    # 3) Store back to Redis (fire-and-forget – no await required)
    if redis_cache:
        await redis_cache.set_cached_prediction(features, result)

    _prediction_counter.labels(source, "miss").inc()
    return result
