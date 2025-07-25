# app/main.py (Enhanced while preserving original structure)
"""
FastAPI application for XGBoost personality prediction model serving.
Enhanced with Redis caching, Prometheus metrics, and production features.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn
import logging
import time

from app.api.endpoints import health, predict, gui
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.metrics import setup_metrics
from app.core.cache import RedisCache
from app.models.model_loader import ModelLoader
from app.models.predictor import PersonalityPredictor

#
predictor = None
redis_cache = None  # Added for caching

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle - startup and shutdown events.
    Enhanced with Redis caching and metrics while preserving original logic.
    """
    global model_loader, predictor, redis_cache
    
    # Startup
    settings = get_settings()
    setup_logging(settings.log_level)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting XGBoost Personality Prediction API")
    
    try:
        # Initialize Redis cache (new feature)
        redis_cache = RedisCache()# Test Redis connection
        if await redis_cache.ping():
            logger.info("Redis cache connected successfully")
        else:
            logger.warning("Redis cache connection failed - running without cache")
            redis_cache = None
            
        # Load the model (preserved from original)
        model_loader = ModelLoader(settings.xgb_model_path)
        await model_loader.load_model()
        logger.info("Model loaded successfully")
        
        # Create single PersonalityPredictor instance (preserved from original)
        predictor = PersonalityPredictor(model_loader)
        logger.info("PersonalityPredictor initialized successfully")
        
        # Store all instances in app state (enhanced)
        app.state.model_loader = model_loader
        app.state.predictor = predictor
        app.state.redis_cache = redis_cache  # Added cache to app state

        
    except Exception as e:
        logger.error(f"Failed to initialize application: {str(e)}")
        raise
    
    yield
    
    # Shutdown (preserved from original)
    logger.info("Shutting down XGBoost Personality Prediction API")
    predictor = None
    model_loader = None
    if hasattr(app.state, 'redis_cache') and app.state.redis_cache:
        await app.state.redis_cache.close()

def create_app() -> FastAPI:
    """
    Factory function to create and configure the FastAPI application.
    Enhanced with metrics and production middleware while preserving original structure.
    
    This function encapsulates all app configuration including:
    - FastAPI instance creation with lifecycle management
    - CORS middleware configuration  
    - Router inclusion for all endpoints (including GUI)
    - Static file serving for GUI assets
    - Prometheus metrics setup (new)
    - Production middleware (new)
    - Root endpoint definition
    
    Returns:
        FastAPI: The fully configured application instance
    """
    # Create FastAPI app (preserved from original)
    app = FastAPI(
        title="XGBoost Personality Prediction API",
        description="API for predicting personality type (Introvert/Extrovert) using XGBoost model with Redis caching and monitoring",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # Setup Prometheus metrics (new feature)
    setup_metrics(app)
    
    # Add request timing middleware (new feature)
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        return response
    
    # Add CORS middleware (preserved from original)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers (preserved from original - includes GUI)
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(predict.router, prefix="/predict", tags=["prediction"])
    app.include_router(gui.router, prefix="/predict", tags=["gui"])  # GUI preserved
    
    # Mount static files for GUI assets (preserved from original)
    try:
        app.mount("/static", StaticFiles(directory="app/static"), name="static")
    except RuntimeError:
        logging.getLogger(__name__).info("Static directory not found - GUI will use default styling")
    
    # Root endpoint with health check for predictor (enhanced)
    @app.get("/")
    async def root():
        """Root endpoint with API information and status."""
        return {
            "message": "XGBoost Personality Prediction API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
            "gui": "/predict/gui",  # GUI endpoint preserved
            "predictor_loaded": predictor is not None,
            "cache_enabled": redis_cache is not None,  # Added cache status
            "metrics": "/metrics"  # Added metrics endpoint
        }
    
    return app

# Create the application instance using the factory function (preserved from original)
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
