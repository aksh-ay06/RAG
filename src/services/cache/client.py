"""Redis-backed answer cache and session history.

Redis is optional: every operation fails open (a cache miss, no history, a
dropped write) rather than failing the request. A circuit breaker stops calling
Redis for a cooldown period after a failure, so an outage costs one short
timeout per cooldown instead of one per call.

Two roles, optionally on two instances:
- cache: disposable cached answers (can be evicted at any time);
- state: session history and the corpus generation counter, which must not be
  evicted (losing the counter could re-serve stale cached answers).
"""

import asyncio
import hashlib
import json
import logging
import time
from datetime import timedelta
from typing import Awaitable, Callable, Iterable, Optional, TypeVar

import redis.asyncio as aioredis
from redis.exceptions import WatchError
from src.auth import readable_groups
from src.config import RedisSettings
from src.schemas.api.ask import AskRequest, AskResponse

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Incremented by the indexing pipeline whenever the searchable corpus changes.
# Part of every answer-cache key, so cached answers built from an older corpus are
# never served again (they simply expire with their TTL).
CORPUS_GENERATION_KEY = "rag:corpus_generation"


class CircuitBreaker:
    """Skip a dependency for ``cooldown_seconds`` after it fails."""

    def __init__(self, cooldown_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._open_until = 0.0

    @property
    def is_open(self) -> bool:
        return self._clock() < self._open_until

    def record_failure(self) -> None:
        self._open_until = self._clock() + self.cooldown_seconds

    def record_success(self) -> None:
        self._open_until = 0.0


class CacheClient:
    """Exact-match answer cache and per-session conversation history."""

    def __init__(self, redis_client: aioredis.Redis, settings: RedisSettings, state_client: Optional[aioredis.Redis] = None):
        """
        :param redis_client: Instance for cached answers
        :param state_client: Instance for sessions and the corpus generation; defaults
            to ``redis_client``, in which case both roles share one circuit breaker
        """
        self.redis = redis_client
        self.state = state_client or redis_client
        self.settings = settings
        self.ttl = int(timedelta(hours=settings.ttl_hours).total_seconds())
        self.session_ttl = int(timedelta(hours=settings.session_ttl_hours).total_seconds())
        self.max_history = settings.session_max_messages
        self.breaker = CircuitBreaker(settings.circuit_breaker_cooldown_seconds)
        self.state_breaker = self.breaker if state_client is None else CircuitBreaker(settings.circuit_breaker_cooldown_seconds)

    @property
    def separate_state_instance(self) -> bool:
        return self.state is not self.redis

    async def close(self) -> None:
        await self.redis.aclose()
        if self.separate_state_instance:
            await self.state.aclose()

    async def _guarded(self, operation: str, call: Callable[[], Awaitable[T]], fallback: T, state: bool = False) -> T:
        """Run a Redis call; on any failure (or while the breaker is open) return ``fallback``."""
        breaker = self.state_breaker if state else self.breaker
        if breaker.is_open:
            return fallback
        try:
            result = await call()
        except Exception as e:
            breaker.record_failure()
            role = "state" if state else "cache"
            logger.warning(
                f"Redis {role} {operation} failed ({type(e).__name__}: {e}); "
                f"skipping it for {breaker.cooldown_seconds:.0f}s"
            )
            return fallback
        breaker.record_success()
        return result

    # ------------------------------------------------------------------
    # Answer cache
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_cache_key(request: AskRequest, corpus_generation: int, groups: Optional[Iterable[str]] = None) -> str:
        """Exact cache key for a request against a given corpus generation.

        Includes the caller's groups: an answer may quote papers that others cannot read.
        """
        key_data = {
            "query": request.query,
            "model": request.model,
            "top_k": request.top_k,
            "use_hybrid": request.use_hybrid,
            "categories": sorted(request.categories) if request.categories else [],
            "corpus_generation": corpus_generation,
            "groups": readable_groups(groups),
        }
        key_string = json.dumps(key_data, sort_keys=True)
        # 16 hex chars = 64 bits of the SHA-256 digest. Collision probability
        # is negligible for a bounded query cache (birthday bound ~2^32 entries).
        key_hash = hashlib.sha256(key_string.encode()).hexdigest()[:16]
        return f"exact_cache:{key_hash}"

    async def corpus_generation(self) -> Optional[int]:
        """The current corpus generation, or None if the state instance cannot be read.

        Read it once per request, before searching, and pass it to both the lookup and the
        store. If the corpus or a paper's access changes while an answer is being written,
        the answer is then stored under the old generation, where no one will find it.

        Without a known generation the answer cache is skipped entirely: guessing
        (e.g. 0) could serve answers built from an older corpus.
        """

        async def read() -> int:
            value = await self.state.get(CORPUS_GENERATION_KEY)
            return int(value) if value else 0

        return await self._guarded("generation read", read, None, state=True)

    async def find_cached_response(
        self, request: AskRequest, groups: Optional[Iterable[str]] = None, *, generation: Optional[int]
    ) -> Optional[AskResponse]:
        """Cached answer for this exact request against corpus ``generation``, if any."""

        if generation is None:
            return None

        async def lookup() -> Optional[AskResponse]:
            key = self._generate_cache_key(request, generation, groups)
            raw = await self.redis.get(key)
            if not raw:
                return None
            try:
                return AskResponse(**json.loads(raw))
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Ignoring undecodable cache entry {key}: {e}")
                return None

        return await self._guarded("cache lookup", lookup, None)

    async def store_response(
        self,
        request: AskRequest,
        response: AskResponse,
        groups: Optional[Iterable[str]] = None,
        *,
        generation: Optional[int],
    ) -> bool:
        """Cache an answer built from corpus ``generation``, as read before searching."""

        if generation is None:
            return False

        async def store() -> bool:
            key = self._generate_cache_key(request, generation, groups)
            return bool(await self.redis.set(key, response.model_dump_json(), ex=self.ttl))

        return await self._guarded("cache store", store, False)

    # ------------------------------------------------------------------
    # Session history
    # ------------------------------------------------------------------

    @staticmethod
    def _session_key(session_id: str, owner: str = "") -> str:
        """``owner`` (``Principal.session_owner``) keeps a leaked session ID from
        opening someone else's conversation."""
        return f"session:{owner}:{session_id}:history" if owner else f"session:{session_id}:history"

    async def get_session_history(self, session_id: str, owner: str = "") -> list[dict]:
        """The most recent messages of the session (oldest first)."""

        async def load() -> list[dict]:
            raw = await self.state.get(self._session_key(session_id, owner))
            if not raw:
                return []
            try:
                return json.loads(raw)[-self.max_history :]
            except json.JSONDecodeError:
                logger.warning(f"Ignoring undecodable history for session {session_id}")
                return []

        return await self._guarded("history load", load, [], state=True)

    async def append_to_session_history(self, session_id: str, user_msg: str, assistant_msg: str, owner: str = "") -> None:
        """Append a user/assistant turn atomically and reset the session TTL.

        Uses WATCH/MULTI so concurrent requests on the same session cannot lose
        each other's turns. History is trimmed to the most recent messages.
        """
        key = self._session_key(session_id, owner)
        max_retries = 5

        async def append() -> None:
            async with self.state.pipeline() as pipe:
                for attempt in range(max_retries):
                    try:
                        await pipe.watch(key)
                        raw = await pipe.get(key)
                        history = json.loads(raw) if raw else []
                        history.append({"role": "user", "content": user_msg})
                        history.append({"role": "assistant", "content": assistant_msg})
                        pipe.multi()
                        pipe.set(key, json.dumps(history[-self.max_history :]), ex=self.session_ttl)
                        await pipe.execute()
                        return
                    except WatchError:
                        # Another request modified the key; back off and retry
                        await asyncio.sleep(0.05 * (attempt + 1))
            logger.warning(f"Gave up appending session history after {max_retries} conflicts for {session_id}")

        await self._guarded("history append", append, None, state=True)
