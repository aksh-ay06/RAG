"""Cache and state on separate Redis instances.

Cached answers are disposable and may be evicted; session history and the corpus
generation counter must not be. Each role gets its own instance and breaker.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.schemas.api.ask import AskRequest, AskResponse
from src.services.cache.client import CORPUS_GENERATION_KEY, CacheClient
from src.services.cache.factory import _redis_kwargs

SETTINGS = SimpleNamespace(ttl_hours=1, session_ttl_hours=1, session_max_messages=10, circuit_breaker_cooldown_seconds=30)
REQUEST = AskRequest(query="q")
RESPONSE = AskResponse(query="q", answer="a", sources=[], chunks_used=0, search_mode="bm25")


def fake_redis(store=None, down=False):
    store = {} if store is None else store
    redis = AsyncMock()
    if down:
        redis.get.side_effect = ConnectionError("down")
        redis.set.side_effect = ConnectionError("down")
    else:
        redis.get.side_effect = lambda key: store.get(key)
        redis.set.side_effect = lambda key, value, ex=None: store.__setitem__(key, value) or True
    redis.store = store
    return redis


async def test_answers_go_to_cache_instance_and_generation_to_state_instance():
    cache, state = fake_redis(), fake_redis({CORPUS_GENERATION_KEY: "7"})
    client = CacheClient(cache, SETTINGS, state_client=state)

    generation = await client.corpus_generation()
    await client.store_response(REQUEST, RESPONSE, generation=generation)

    assert list(cache.store) == [CacheClient._generate_cache_key(REQUEST, 7)]
    assert list(state.store) == [CORPUS_GENERATION_KEY]
    assert (await client.find_cached_response(REQUEST, generation=generation)).answer == "a"


async def test_session_history_reads_from_state_instance():
    cache, state = fake_redis(), fake_redis({"session:s:history": '[{"role": "user", "content": "hi"}]'})
    client = CacheClient(cache, SETTINGS, state_client=state)

    assert await client.get_session_history("s") == [{"role": "user", "content": "hi"}]
    cache.get.assert_not_awaited()


async def test_cache_outage_does_not_disable_sessions():
    cache, state = fake_redis(down=True), fake_redis({CORPUS_GENERATION_KEY: "1", "session:s:history": "[]"})
    client = CacheClient(cache, SETTINGS, state_client=state)

    assert await client.find_cached_response(REQUEST, generation=await client.corpus_generation()) is None  # cache breaker opens
    assert client.breaker.is_open and not client.state_breaker.is_open
    assert await client.get_session_history("s") == []
    state.get.assert_awaited()


async def test_unreadable_generation_skips_cache_instead_of_guessing():
    """Treating an unreadable generation as 0 could serve answers from an older corpus."""
    cache, state = fake_redis({CacheClient._generate_cache_key(REQUEST, 0): RESPONSE.model_dump_json()}), fake_redis(down=True)
    client = CacheClient(cache, SETTINGS, state_client=state)

    generation = await client.corpus_generation()
    assert generation is None
    assert await client.find_cached_response(REQUEST, generation=generation) is None
    assert await client.store_response(REQUEST, RESPONSE, generation=generation) is False
    cache.get.assert_not_awaited()


def test_single_instance_shares_one_breaker():
    client = CacheClient(fake_redis(), SETTINGS)

    assert client.state is client.redis
    assert client.state_breaker is client.breaker
    assert client.separate_state_instance is False


def test_generation_bump_targets_state_instance_when_configured():
    redis_settings = SimpleNamespace(
        host="redis", port=6379, db=0, state_host="redis-state", state_port=6380, state_db=1,
        password="", decode_responses=True, socket_timeout=0.5, socket_connect_timeout=1.0,
    )

    assert _redis_kwargs(redis_settings, state=True)["host"] == "redis-state"
    assert _redis_kwargs(redis_settings, state=True)["port"] == 6380
    assert _redis_kwargs(redis_settings)["host"] == "redis"
    single = SimpleNamespace(**{**vars(redis_settings), "state_host": ""})
    assert _redis_kwargs(single, state=True)["host"] == "redis"


async def test_close_closes_both_instances():
    cache, state = MagicMock(aclose=AsyncMock()), MagicMock(aclose=AsyncMock())

    await CacheClient(cache, SETTINGS, state_client=state).close()

    cache.aclose.assert_awaited_once()
    state.aclose.assert_awaited_once()
