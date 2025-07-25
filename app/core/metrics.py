# app/core/metrics.py
from prometheus_client import Counter, Histogram, Gauge, Info
from prometheus_fastapi_instrumentator import Instrumentator

# Application-specific metrics
app_info = Info('xgb_api_info', 'XGBoost API information')
app_info.info({
    'version': '1.0.0',
    'model_type': 'xgboost',
    'prediction_task': 'personality_classification'
})

model_load_time = Gauge(
    'model_load_duration_seconds',
    'Time taken to load the XGBoost model'
)

redis_connection_errors = Counter(
    'redis_connection_errors_total',
    'Total Redis connection errors'
)

def setup_metrics(app):
    """Initialize Prometheus metrics for the FastAPI application"""
    # Create instrumentator instance
    instrumentator = Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        should_respect_env_var=True,
        should_instrument_requests_inprogress=True,
        excluded_handlers=[".*admin.*", "/metrics"],
        env_var_name="ENABLE_METRICS",
        inprogress_name="fastapi_inprogress",
        inprogress_labels=True,
    )
    
    # Add custom metrics
    instrumentator.add(
        lambda info: model_load_time.set(info.response.elapsed.total_seconds())
        if info.request.url.path == "/health/ready" 
        else None
    )
    
    # Instrument the app
    instrumentator.instrument(app)
    
    # Expose metrics endpoint
    instrumentator.expose(app, endpoint="/metrics", include_in_schema=False)
    
    return instrumentator
