"""
FastAPI application for XGBoost personality prediction model serving.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import logging

from fastapi.staticfiles import StaticFiles
from app.api.endpoints import health, predict, gui
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.models.model_loader import ModelLoader
from app.models.predictor import PersonalityPredictor  # Add this import

# Global instances - both model loader and predictor
model_loader = None
predictor = None  # Add global predictor instance

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle - startup and shutdown events."""
    global model_loader, predictor  # Add predictor to global scope
    
    # Startup
    settings = get_settings()
    setup_logging(settings.log_level)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting XGBoost Personality Prediction API")
    
    try:
        # Load the model
        model_loader = ModelLoader(settings.xgb_model_path)
        await model_loader.load_model()
        logger.info("Model loaded successfully")
        
        # Create single PersonalityPredictor instance
        predictor = PersonalityPredictor(model_loader)
        logger.info("PersonalityPredictor initialized successfully")
        
        # Store both in app state for access in endpoints
        app.state.model_loader = model_loader
        app.state.predictor = predictor  # Add predictor to app state
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {str(e)}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down XGBoost Personality Prediction API")
    predictor = None  # Clean up predictor reference
    model_loader = None  # Clean up model loader reference

def create_app() -> FastAPI:
    """
    Factory function to create and configure the FastAPI application.
    
    This function encapsulates all app configuration including:
    - FastAPI instance creation with lifecycle management
    - CORS middleware configuration
    - Router inclusion for all endpoints
    - Static file serving for GUI assets
    - Root endpoint definition
    
    Returns:
        FastAPI: The fully configured application instance
    """
    # Create FastAPI app with updated lifespan configuration
    app = FastAPI(
        title="XGBoost Personality Prediction API",
        description="API for predicting personality type (Introvert/Extrovert) using XGBoost model",
        version="1.0.0",
        lifespan=lifespan  # Uses updated lifespan function
    )
    
    # Add CORS middleware (preserving existing configuration)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers (preserving existing configuration)
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(predict.router, prefix="/predict", tags=["prediction"])
    app.include_router(gui.router, prefix="/predict", tags=["gui"])
    
    # Mount static files for GUI assets
    try:
        app.mount("/static", StaticFiles(directory="app/static"), name="static")
    except RuntimeError:
        logging.getLogger(__name__).info("Static directory not found - GUI will use default styling")
    
    # Root endpoint with health check for predictor
    @app.get("/")
    async def root():
        """Root endpoint with API information and status."""
        return {
            "message": "XGBoost Personality Prediction API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
            "gui": "/predict/gui",
            "predictor_loaded": predictor is not None  # Add predictor status
        }
    
    return app

# Create the application instance using the factory function
app = create_app()

# Keep existing main execution block unchanged
if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
