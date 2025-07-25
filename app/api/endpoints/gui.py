# app/api/endpoints/gui.py (Enhanced while preserving original functionality)
from fastapi import APIRouter, Request, Form, status, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import logging
import time
from prometheus_client import Counter, Histogram

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
logger = logging.getLogger(__name__)

# Prometheus metrics for GUI
gui_requests = Counter(
    'gui_requests_total',
    'Total GUI requests',
    ['endpoint', 'method']
)

gui_prediction_duration = Histogram(
    'gui_prediction_duration_seconds',
    'Time spent on GUI predictions'
)

# --------------------------------#
# Render empty GUI form (GET)    #
# --------------------------------#
@router.get(
    "/gui",
    response_class=HTMLResponse,
    tags=["gui"],
    summary="Render GUI form for single prediction",
)
async def render_gui(request: Request):
    """Render the GUI form for single prediction (preserved from original)"""
    gui_requests.labels(endpoint='gui_form', method='GET').inc()
    
    return templates.TemplateResponse(
        name="gui_form.html",
        context={"request": request, "result": None}
    )

# ------------------------------------#
# Handle submitted form data (POST)  #
# ------------------------------------#
@router.post(
    "/gui",
    response_class=HTMLResponse,
    tags=["gui"],
    summary="Handle form submission and show prediction with caching",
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
    """
    Handle form submission and show prediction result using singleton predictor.
    Enhanced with Redis caching for improved performance.
    """
    start_time = time.time()
    gui_requests.labels(endpoint='gui_predict', method='POST').inc()
    
    try:
        # Build feature dict identical to API schema (preserved from original)
        features = {
            "Time_spent_Alone": time_spent_alone,
            "Stage_fear": stage_fear,
            "Social_event_attendance": social_event_attendance,
            "Going_outside": going_outside,
            "Drained_after_socializing": drained_after_socializing,
            "Friends_circle_size": friends_circle_size,
            "Post_frequency": post_frequency,
        }

        # Get singleton predictor from app state (preserved from original)
        if not hasattr(request.app.state, 'predictor'):
            raise HTTPException(status_code=503, detail="Predictor not initialized")
        
        predictor = request.app.state.predictor
        redis_cache = getattr(request.app.state, 'redis_cache', None)
        
        if predictor is None:
            raise HTTPException(status_code=503, detail="Predictor not loaded")
        
        # Try to get from cache first (new feature)
        prediction_result = None
        cache_hit = False
        
        if redis_cache:
            try:
                prediction_result = await redis_cache.get_cached_prediction(features)
                if prediction_result:
                    cache_hit = True
                    prediction_result['cache_hit'] = True
                    logger.info("GUI prediction served from cache")
            except Exception as cache_error:
                logger.warning(f"Cache retrieval failed: {cache_error}")
        
        # Make prediction if not cached (preserved original logic)
        if not prediction_result:
            prediction_result = predictor.predict_single(features)
            prediction_result['cache_hit'] = False
            
            # Cache the result (new feature)
            if redis_cache:
                try:
                    await redis_cache.set_cached_prediction(features, prediction_result)
                    logger.info("GUI prediction cached for future use")
                except Exception as cache_error:
                    logger.warning(f"Cache storage failed: {cache_error}")
        
        # Record metrics
        gui_prediction_duration.observe(time.time() - start_time)
        logger.info(f"GUI prediction successful: {prediction_result}")

        # Render result page (preserved from original)
        return templates.TemplateResponse(
            name="gui_result.html",
            context={
                "request": request,
                "result": prediction_result,
                "input": features,
                "cache_hit": cache_hit,  # Added cache status for display
                "processing_time": f"{(time.time() - start_time) * 1000:.1f}ms"  # Added timing info
            },
            status_code=status.HTTP_200_OK,
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is (preserved from original)
        raise
    except Exception as e:
        logger.error(f"GUI prediction failed: {str(e)}")
        
        # Render error in the form (preserved from original)
        return templates.TemplateResponse(
            name="gui_form.html",
            context={
                "request": request,
                "result": None,
                "error_message": f"Prediction failed: {str(e)}"
            },
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
