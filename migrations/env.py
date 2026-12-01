"""Alembic environment.

Migrations run as a dedicated step before the API and Airflow start (the
``migrate`` service in compose.yml, or ``make migrate`` locally), never from
application startup: several API workers and Airflow running DDL at once could
race each other.
"""

from alembic import context
from sqlalchemy import create_engine, pool, text

import src.models.paper  # noqa: F401  registers models on Base.metadata
from src.config import get_settings
from src.db.interfaces.postgresql import Base

# Arbitrary constant; serializes concurrent migration runs on PostgreSQL.
_MIGRATION_LOCK_ID = 7_316_204


def _database_url() -> str:
    return context.config.get_main_option("sqlalchemy.url") or get_settings().postgres_database_url


def run_migrations_offline() -> None:
    context.configure(url=_database_url(), target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            if connection.dialect.name == "postgresql":
                # Held until the transaction ends: a second concurrent run waits,
                # then finds the schema already at head.
                connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _MIGRATION_LOCK_ID})
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
