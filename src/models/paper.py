import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from src.db.interfaces.postgresql import Base


class Paper(Base):
    __tablename__ = "papers"

    # Core arXiv metadata
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    arxiv_id = Column(String, unique=True, nullable=False, index=True)
    title = Column(String, nullable=False)
    authors = Column(JSON, nullable=False)
    abstract = Column(Text, nullable=False)
    categories = Column(JSON, nullable=False)
    published_date = Column(DateTime, nullable=False)
    pdf_url = Column(String, nullable=False)

    # Parsed PDF content (added for comprehensive storage)
    raw_text = Column(Text, nullable=True)
    sections = Column(JSON, nullable=True)
    references = Column(JSON, nullable=True)

    # PDF processing metadata
    parser_used = Column(String, nullable=True)
    parser_metadata = Column(JSON, nullable=True)
    pdf_processed = Column(Boolean, default=False, nullable=False)
    pdf_processing_date = Column(DateTime, nullable=True)

    # Timestamps
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    # Row version, incremented by SQLAlchemy on every ORM UPDATE that changes the row
    # (see __mapper_args__). Used instead of updated_at to detect changes: wall
    # clocks have coarse resolution (two writes can share a timestamp) and can jump
    # backwards, so timestamps cannot reliably order versions of a row.
    version = Column(Integer, nullable=False, default=1, server_default="1")

    # Search index watermark: the ``version`` last written to OpenSearch. NULL means
    # never indexed. The paper needs (re)indexing whenever ``version`` differs.
    indexed_version = Column(Integer, nullable=True)

    # version_id_col also makes ORM updates optimistic: an UPDATE that finds the row
    # at a different version than it loaded raises StaleDataError instead of
    # silently overwriting a concurrent change.
    __mapper_args__ = {"version_id_col": version}


# Idempotent DDL for columns added after the table was first created.
# Base.metadata.create_all only creates missing tables, never missing columns.
# Replace with Alembic migrations once schema changes become more frequent.
PAPER_SCHEMA_PATCHES = [
    "ALTER TABLE papers ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE papers ADD COLUMN IF NOT EXISTS indexed_version INTEGER",
]