import logging

import redis
import redis.asyncio as aioredis
from src.config import RedisSettings, Settings
from src.services.cache.client import CORPUS_GENERATION_KEY, CacheClient

logger = logging.getLogger(__name__)


def _redis_kwargs(redis_settings: RedisSettings) -> dict:
    return {
        "host": redis_settings.host,
        "port": redis_settings.port,
        "password": redis_settings.password or None,
        "db": redis_settings.db,
        "decode_responses": redis_settings.decode_responses,
        "socket_timeout": redis_settings.socket_timeout,
        "socket_connect_timeout": redis_settings.socket_connect_timeout,
    }


async def make_cache_client(settings: Settings) -> CacheClient:
    """Create the cache client.

    Always returns a client, even if Redis is unreachable at startup: the client
    fails open per call and resumes using Redis once it is back, instead of the
    process running without a cache until it is restarted.
    """
    client = CacheClient(aioredis.Redis(**_redis_kwargs(settings.redis)), settings.redis)
    try:
        await client.redis.ping()
        logger.info(f"Connected to Redis at {settings.redis.host}:{settings.redis.port}")
    except Exception as e:
        logger.warning(f"Redis unreachable at startup ({e}); caching and session history are disabled until it recovers")
    return client


def bump_corpus_generation(settings: Settings) -> bool:
    """Invalidate cached answers after the searchable corpus changed.

    Synchronous, for the Airflow indexing task. Best effort: if Redis is down the
    worst case is that stale answers are served until their TTL expires.
    """
    try:
        client = redis.Redis(**_redis_kwargs(settings.redis))
        generation = client.incr(CORPUS_GENERATION_KEY)
        logger.info(f"Corpus generation is now {generation}; cached answers from earlier generations are no longer served")
        return True
    except Exception as e:
        logger.warning(f"Could not bump corpus generation ({e}); cached answers may be stale until they expire")
        return False
