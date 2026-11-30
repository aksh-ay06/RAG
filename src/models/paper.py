import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, String, Text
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

    # Search index watermark: the ``updated_at`` of the row version last written to
    # OpenSearch. NULL means never indexed. The paper needs (re)indexing whenever
    # ``updated_at`` moves past it. Storing the row's own version, rather than a
    # wall-clock time, avoids comparing clocks or mixing naive and aware datetimes.
    indexed_updated_at = Column(DateTime, nullable=True)


# Idempotent DDL for columns added after the table was first created.
# Base.metadata.create_all only creates missing tables, never missing columns.
# Replace with Alembic migrations once schema changes become more frequent.
PAPER_SCHEMA_PATCHES = [
    "ALTER TABLE papers ADD COLUMN IF NOT EXISTS indexed_updated_at TIMESTAMP",
]