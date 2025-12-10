"""Intelligent caching strategies."""
import logging
import hashlib
import json
from typing import Optional, Any
from datetime import datetime, timedelta
from cachetools import TTLCache
from sqlalchemy.orm import Session

from src.database import CacheEntry, SessionLocal
from src.config import settings

logger = logging.getLogger(__name__)


class CacheManager:
    """Cache manager with TTL and database persistence."""
    
    def __init__(self, ttl: int = None, maxsize: int = 1000):
        """Initialize cache manager.
        
        Args:
            ttl: Time to live in seconds
            maxsize: Maximum cache size
        """
        self.ttl = ttl or settings.cache_ttl
        self.memory_cache = TTLCache(maxsize=maxsize, ttl=self.ttl)
        self.enabled = settings.cache_enabled
    
    def _generate_key(self, query: str, filters: Optional[dict] = None) -> str:
        """Generate cache key from query and filters.
        
        Args:
            query: Query text
            filters: Optional filters
            
        Returns:
            Cache key
        """
        key_data = {'query': query, 'filters': filters or {}}
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, query: str, filters: Optional[dict] = None) -> Optional[Any]:
        """Get cached value.
        
        Args:
            query: Query text
            filters: Optional filters
            
        Returns:
            Cached value or None
        """
        if not self.enabled:
            return None
        
        key = self._generate_key(query, filters)
        
        # Try memory cache first
        if key in self.memory_cache:
            logger.debug(f"Cache hit (memory): {key[:8]}")
            return self.memory_cache[key]
        
        # Try database cache
        db = SessionLocal()
        try:
            cache_entry = db.query(CacheEntry).filter(
                CacheEntry.cache_key == key,
                CacheEntry.expires_at > datetime.utcnow()
            ).first()
            
            if cache_entry:
                logger.debug(f"Cache hit (database): {key[:8]}")
                value = json.loads(cache_entry.cache_value)
                # Also store in memory cache
                self.memory_cache[key] = value
                return value
            
            logger.debug(f"Cache miss: {key[:8]}")
            return None
        
        finally:
            db.close()
    
    def set(self, query: str, value: Any, filters: Optional[dict] = None,
           custom_ttl: Optional[int] = None):
        """Set cache value.
        
        Args:
            query: Query text
            value: Value to cache
            filters: Optional filters
            custom_ttl: Custom TTL in seconds
        """
        if not self.enabled:
            return
        
        key = self._generate_key(query, filters)
        ttl = custom_ttl or self.ttl
        
        # Store in memory cache
        self.memory_cache[key] = value
        
        # Store in database
        db = SessionLocal()
        try:
            expires_at = datetime.utcnow() + timedelta(seconds=ttl)
            
            # Check if entry exists
            existing = db.query(CacheEntry).filter(
                CacheEntry.cache_key == key
            ).first()
            
            if existing:
                existing.cache_value = json.dumps(value)
                existing.expires_at = expires_at
            else:
                cache_entry = CacheEntry(
                    cache_key=key,
                    cache_value=json.dumps(value),
                    expires_at=expires_at
                )
                db.add(cache_entry)
            
            db.commit()
            logger.debug(f"Cached value: {key[:8]}")
        
        except Exception as e:
            db.rollback()
            logger.warning(f"Failed to cache value: {e}")
        
        finally:
            db.close()
    
    def clear(self):
        """Clear all caches."""
        self.memory_cache.clear()
        
        db = SessionLocal()
        try:
            db.query(CacheEntry).delete()
            db.commit()
            logger.info("Cache cleared")
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to clear cache: {e}")
        finally:
            db.close()
    
    def cleanup_expired(self):
        """Remove expired cache entries."""
        db = SessionLocal()
        try:
            deleted = db.query(CacheEntry).filter(
                CacheEntry.expires_at < datetime.utcnow()
            ).delete()
            db.commit()
            logger.info(f"Cleaned up {deleted} expired cache entries")
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to cleanup cache: {e}")
        finally:
            db.close()



