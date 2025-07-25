# app/core/cache.py (Corrected implementation)
import redis.asyncio as redis
import json
import hashlib
from typing import Dict, Any, Optional
import os
import logging

logger = logging.getLogger(__name__)

class RedisCache:
    """Redis caching implementation with proper async/await patterns"""
    
    def __init__(self):
        """Initialize Redis connection with environment configuration"""
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        
        try:
            # Use redis.asyncio for proper async support
            self.redis_client = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True
            )
            
            logger.info(f"Redis cache initialized for {redis_url}")
            
        except Exception as e:
            logger.error(f"Redis connection failed: {e}")
            self.redis_client = None
        
        self.default_ttl = 3600  # 1 hour default TTL
    
    def _generate_cache_key(self, prefix: str, data: Dict[str, Any]) -> str:
        """Generate a unique cache key from prediction features"""
        # Sort keys for consistent hashing across identical feature sets
        sorted_data = json.dumps(data, sort_keys=True)
        hash_key = hashlib.md5(sorted_data.encode()).hexdigest()
        return f"xgb_prediction:{prefix}:{hash_key}"
    
    async def get_cached_prediction(self, features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Retrieve cached prediction result - PROPERLY ASYNC"""
        if not self.redis_client:
            return None
            
        try:
            cache_key = self._generate_cache_key("single", features)
            cached_result = await self.redis_client.get(cache_key)  # AWAIT here
            
            if cached_result:
                result = json.loads(cached_result)
                logger.debug(f"Cache hit for key: {cache_key}")
                return result
                
            logger.debug(f"Cache miss for key: {cache_key}")
            return None
            
        except Exception as e:
            logger.error(f"Cache get error: {e}")
            return None
    
    async def set_cached_prediction(
        self, 
        features: Dict[str, Any], 
        prediction: Dict[str, Any], 
        ttl: int = None
    ):
        """Cache prediction result with TTL - PROPERLY ASYNC"""
        if not self.redis_client:
            return
            
        try:
            cache_key = self._generate_cache_key("single", features)
            ttl = ttl or self.default_ttl
            
            # Remove cache_hit flag before caching to avoid confusion
            prediction_to_cache = prediction.copy()
            prediction_to_cache.pop('cache_hit', None)
            
            await self.redis_client.setex(  # AWAIT here
                cache_key, 
                ttl, 
                json.dumps(prediction_to_cache)
            )
            
            logger.debug(f"Cached prediction with key: {cache_key}, TTL: {ttl}s")
            
        except Exception as e:
            logger.error(f"Cache set error: {e}")
    
    async def ping(self) -> bool:
        """Test Redis connection"""
        if not self.redis_client:
            return False
        try:
            await self.redis_client.ping()
            return True
        except Exception:
            return False
    
    async def close(self):
        """Close Redis connection"""
        if self.redis_client:
            await self.redis_client.close()
