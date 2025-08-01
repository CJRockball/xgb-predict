"""
HTML GUI routes – now entirely delegate prediction work to the central
prediction_service so that metrics, caching and business logic remain in a
single place.
"""

from __future__ import annotations

import logging
import time
from typing import Dict

from fastapi import APIRouter, Request, Form, status, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from prometheus_client import Counter, Histogram

from app.services.prediction_service import predict as predict_service

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# GUI-specific Prometheus metrics                                             #
# --------------------------------------------------------------------------- #
_gui_requests_total = Counter(
    "gui_requests_total",
    "Total GUI form requests",
)

_gui_latency = Histogram(
    "gui_prediction_latency_seconds",
    "Latency of GUI predictions",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)


# --------------------------------------------------------------------------- #
# GET – render empty form                                                     #
# --------------------------------------------------------------------------- #
@router.get(
    "/gui",
    response_class=HTMLResponse,
    summary="Render GUI form",
)
async def render_gui(request: Request):
    _gui_requests_total.inc()
    return templates.TemplateResponse(
        "gui_form.html",
        {"request": request, "result": None},
    )


# --------------------------------------------------------------------------- #
# POST – handle form submission                                               #
# --------------------------------------------------------------------------- #
@router.post(
    "/gui",
    response_class=HTMLResponse,
    summary="Handle GUI form submission",
)
async def handle_gui(
    request: Request,
    time_spent_alone: float = Form(...),
    stage_fear: str = Form(...),
    social_event_attendance: float = Form(...),
    going_outside: float = Form(...),
    drained_after_socializing: str = Form(...),
    friends_circle_size: float = Form(...),
    post_frequency: float = Form(...),
):
    start = time.perf_counter()

    try:
        # Convert raw form inputs to model-column mapping
        features: Dict = {
            "Time_spent_Alone": time_spent_alone,
            "Stage_fear": stage_fear,
            "Social_event_attendance": social_event_attendance,
            "Going_outside": going_outside,
            "Drained_after_socializing": drained_after_socializing,
            "Friends_circle_size": friends_circle_size,
            "Post_frequency": post_frequency,
        }

        predictor = request.app.state.predictor
        redis_cache = getattr(request.app.state, "redis_cache", None)

        result = await predict_service(
            features=features,
            predictor=predictor,
            redis_cache=redis_cache,
            source="gui",
        )

        elapsed = time.perf_counter() - start
        _gui_latency.observe(elapsed)

        return templates.TemplateResponse(
            "gui_result.html",
            {
                "request": request,
                "result": result,
                "input": features,
                "cache_hit": result.get("cache_hit", False),
                "processing_time": f"{elapsed * 1_000:.1f} ms",
            },
            status_code=status.HTTP_200_OK,
        )

    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover
        logger.exception("GUI prediction failed: %s", exc)
        return templates.TemplateResponse(
            "gui_form.html",
            {
                "request": request,
                "result": None,
                "error_message": f"Prediction failed: {exc}",
            },
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
