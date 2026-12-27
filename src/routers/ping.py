import asyncio
import logging
from typing import Awaitable, Callable

from fastapi import APIRouter
from sqlalchemy import text

from ..dependencies import CacheDep, DatabaseDep, OllamaDep, OpenSearchDep, RerankerDep, SettingsDep
from ..schemas.api.health import HealthResponse, ServiceStatus

logger = logging.getLogger(__name__)

router = APIRouter()

# Each dependency check must finish well inside the container health probe's 10 s.
CHECK_TIMEOUT_SECONDS = 5.0


async def _check(name: str, check: Callable[[], Awaitable[ServiceStatus]]) -> ServiceStatus:
    try:
        return await asyncio.wait_for(check(), timeout=CHECK_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return ServiceStatus(status="unhealthy", message=f"No response within {CHECK_TIMEOUT_SECONDS:.0f}s")
    except Exception as e:
        logger.warning(f"Health check for {name} failed: {e}")
        return ServiceStatus(status="unhealthy", message=str(e))


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    settings: SettingsDep,
    database: DatabaseDep,
    opensearch_client: OpenSearchDep,
    ollama_client: OllamaDep,
    cache_client: CacheDep,
    reranker: RerankerDep,
) -> HealthResponse:
    """Dependency health for monitoring and load balancer probes.

    Checks run concurrently, each with its own timeout, and the synchronous
    database and OpenSearch calls run in worker threads so a hung dependency
    cannot block the event loop or the probe.
    """

    async def database_status() -> ServiceStatus:
        def ping_database():
            with database.get_session() as session:
                session.execute(text("SELECT 1"))

        await asyncio.to_thread(ping_database)
        return ServiceStatus(status="healthy", message="Connected successfully")

    async def opensearch_status() -> ServiceStatus:
        if not await asyncio.to_thread(opensearch_client.health_check):
            return ServiceStatus(status="unhealthy", message="Not responding")
        stats = await asyncio.to_thread(opensearch_client.get_index_stats)
        return ServiceStatus(
            status="healthy",
            message=f"Index '{stats.get('index_name', 'unknown')}' with {stats.get('document_count', 0)} documents",
        )

    async def ollama_status() -> ServiceStatus:
        health = await ollama_client.health_check()
        return ServiceStatus(status=health["status"], message=health["message"])

    async def relevance_check_status() -> ServiceStatus:
        if reranker is not None:
            return ServiceStatus(status="healthy", message="Questions the papers do not cover are declined")
        if not settings.reranker.enabled:
            return ServiceStatus(status="disabled", message="Turned off by RERANKER__ENABLED")
        return ServiceStatus(
            status="unhealthy", message="Model failed to load: questions the papers do not cover may get invented answers"
        )

    def redis_status(connection):
        async def check() -> ServiceStatus:
            await connection.ping()
            return ServiceStatus(status="healthy", message="Connected (optional: requests continue without it)")

        return check

    async def cache_not_configured() -> ServiceStatus:
        return ServiceStatus(status="unhealthy", message="Cache not configured")

    checks = {
        "database": database_status,
        "opensearch": opensearch_status,
        "ollama": ollama_status,
        "relevance_check": relevance_check_status,
        "redis": redis_status(cache_client.redis) if cache_client is not None else cache_not_configured,
    }
    if cache_client is not None and getattr(cache_client, "separate_state_instance", False) is True:
        checks["redis_state"] = redis_status(cache_client.state)
    results = await asyncio.gather(*(_check(name, check) for name, check in checks.items()))
    services = dict(zip(checks, results))

    # Redis is optional, so neither instance degrades overall status.
    required_healthy = (
        all(services[name].status == "healthy" for name in ("database", "opensearch", "ollama"))
        and services["relevance_check"].status != "unhealthy"
    )
    return HealthResponse(
        status="ok" if required_healthy else "degraded",
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
