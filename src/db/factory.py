from src.config import get_settings
from src.db.interfaces.base import BaseDatabase
from src.db.interfaces.postgresql import PostgreSQLDatabase, PostgreSQLSettings
from src.models.paper import PAPER_SCHEMA_PATCHES  # also registers Paper with Base.metadata before create_all


def make_database() -> BaseDatabase:
    settings = get_settings()

    config = PostgreSQLSettings(
        database_url=settings.postgres_database_url,
        echo_sql=settings.postgres_echo_sql,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )

    database = PostgreSQLDatabase(config=config)
    database.startup()
    database.apply_schema_patches(PAPER_SCHEMA_PATCHES)
    return database
