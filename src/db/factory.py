import src.models.paper  # noqa: F401  registers models on Base.metadata
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase
from src.db.interfaces.postgresql import PostgreSQLDatabase, PostgreSQLSettings


def make_database(connect: bool = True) -> BaseDatabase:
    """PostgreSQL, whose schema must already be migrated (``alembic upgrade head``).

    :param connect: check the connection and schema now, raising if either is missing;
        False connects on first use, for callers that can run without the database
    """
    settings = get_settings()

    config = PostgreSQLSettings(
        database_url=settings.postgres_database_url,
        echo_sql=settings.postgres_echo_sql,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )

    database = PostgreSQLDatabase(config=config)
    database.startup(connect=connect)
    return database
