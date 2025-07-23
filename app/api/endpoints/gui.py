from fastapi import APIRouter, Request, Form, status, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import logging

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
logger = logging.getLogger(__name__)

# --------------------------------#
# Render empty GUI form (GET)     #
# --------------------------------#
@router.get(
    "/gui",
    response_class=HTMLResponse,
    tags=["GUI"],
    summary="Render GUI form for single prediction",
)
async def render_gui(request: Request):
    """Render the GUI form for single prediction"""
    return templates.TemplateResponse(
        name="gui_form.html",
        context={"request": request, "result": None}
    )

# ------------------------------------#
# Handle submitted form data (POST)   #
# ------------------------------------#
@router.post(
    "/gui",
    response_class=HTMLResponse,
    tags=["GUI"],
    summary="Handle form submission and show prediction",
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
    """Handle form submission and show prediction result using singleton predictor"""
    try:
        # Build feature dict identical to API schema
        features = {
            "Time_spent_Alone": time_spent_alone,
            "Stage_fear": stage_fear,
            "Social_event_attendance": social_event_attendance,
            "Going_outside": going_outside,
            "Drained_after_socializing": drained_after_socializing,
            "Friends_circle_size": friends_circle_size,
            "Post_frequency": post_frequency,
        }

        # Get singleton predictor from app state (CHANGED)
        if not hasattr(request.app.state, 'predictor'):
            raise HTTPException(status_code=503, detail="Predictor not initialized")
        
        predictor = request.app.state.predictor
        
        if predictor is None:
            raise HTTPException(status_code=503, detail="Predictor not loaded")
        
        # Make prediction using singleton predictor (CHANGED - no instantiation)
        prediction_result = predictor.predict_single(features)
        
        logger.info(f"GUI prediction successful: {prediction_result}")

        # Render result page
        return templates.TemplateResponse(
            name="gui_result.html",
            context={
                "request": request,
                "result": prediction_result,
                "input": features,
            },
            status_code=status.HTTP_200_OK,
        )
    
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"GUI prediction failed: {str(e)}")
        
        # Render error in the form
        return templates.TemplateResponse(
            name="gui_form.html",
            context={
                "request": request,
                "result": None,
                "error_message": f"Prediction failed: {str(e)}"
            },
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
