"""Alembic migrations: fresh installs, legacy databases, and model/schema drift."""

import uuid
from datetime import datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

import src.models.paper  # noqa: F401
from src.db.interfaces.postgresql import Base

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def db_url(tmp_path) -> str:
    return f"sqlite:///{tmp_path / 'test.sqlite'}"


@pytest.fixture
def alembic_config(db_url) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", db_url)
    return config


def columns(db_url: str) -> set[str]:
    return {c["name"] for c in sa.inspect(sa.create_engine(db_url)).get_columns("papers")}


def insert_paper(engine, arxiv_id: str, **extra) -> uuid.UUID:
    paper_id = uuid.uuid4()
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO papers (id, arxiv_id, title, authors, abstract, categories, published_date, pdf_url, pdf_processed"
                + "".join(f", {k}" for k in extra)
                + ") VALUES (:id, :arxiv_id, 't', '[]', 'a', '[]', :published, 'u', 0"
                + "".join(f", :{k}" for k in extra)
                + ")"
            ),
            {"id": paper_id.hex, "arxiv_id": arxiv_id, "published": datetime(2024, 1, 1), **extra},
        )
    return paper_id


def arxiv_ids(engine) -> dict[str, tuple]:
    with engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT arxiv_id, arxiv_version, indexed_version FROM papers")).all()
    return {row[0]: (row[1], row[2]) for row in rows}


def test_fresh_database_matches_model(alembic_config, db_url):
    command.upgrade(alembic_config, "head")

    assert columns(db_url) == {c.name for c in Base.metadata.tables["papers"].columns}


def test_upgrade_is_repeatable(alembic_config, db_url):
    command.upgrade(alembic_config, "head")
    command.upgrade(alembic_config, "head")

    assert "version" in columns(db_url)


def test_adopts_database_created_by_old_create_all_startup(alembic_config, db_url):
    # A pre-Alembic deployment: table exists, no alembic_version table.
    command.upgrade(alembic_config, "0001_baseline")
    engine = sa.create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(sa.text("DROP TABLE alembic_version"))
    insert_paper(engine, "2401.00001")

    command.upgrade(alembic_config, "head")

    assert arxiv_ids(engine) == {"2401.00001": (None, None)}
    assert "pdf_attempts" in columns(db_url)


def test_drops_interim_timestamp_watermark_column(alembic_config, db_url):
    command.upgrade(alembic_config, "0001_baseline")
    engine = sa.create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(sa.text("ALTER TABLE papers ADD COLUMN indexed_updated_at TIMESTAMP"))

    command.upgrade(alembic_config, "head")

    assert "indexed_updated_at" not in columns(db_url)


def test_versioned_ids_are_normalized_and_revisions_merged(alembic_config, db_url):
    command.upgrade(alembic_config, "0002_index_watermark")
    engine = sa.create_engine(db_url)
    insert_paper(engine, "2401.00001v1", indexed_version=1)
    insert_paper(engine, "2401.00001v2", indexed_version=1)
    insert_paper(engine, "2401.00002v3", indexed_version=1)
    insert_paper(engine, "solv-int/9901001v1")
    insert_paper(engine, "2401.00003")  # already unsuffixed

    command.upgrade(alembic_config, "head")

    assert arxiv_ids(engine) == {
        "2401.00001": (2, None),  # v2 kept, v1 removed; re-indexed under the new ID
        "2401.00002": (3, None),
        "solv-int/9901001": (1, None),  # a "v" inside the ID is not a version
        "2401.00003": (None, None),
    }


def test_downgrade_and_upgrade_round_trip(alembic_config, db_url):
    command.upgrade(alembic_config, "head")
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")

    assert columns(db_url) == {c.name for c in Base.metadata.tables["papers"].columns}
