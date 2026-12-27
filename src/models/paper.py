"""Paper model. The schema is managed by Alembic migrations in ``migrations/``."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from src.db.interfaces.postgresql import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Paper(Base):
    __tablename__ = "papers"

    # Core arXiv metadata. arxiv_id has no version suffix ("2401.00001"); the latest
    # revision seen is arxiv_version, so revisions update one paper instead of
    # creating duplicates.
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    arxiv_id = Column(String, unique=True, nullable=False, index=True)
    arxiv_version = Column(Integer, nullable=True)
    # arXiv's <updated> for that revision (when it was submitted). Detects revisions
    # even if the API returns IDs without a version suffix.
    arxiv_updated_at = Column(DateTime(timezone=True), nullable=True)
    title = Column(String, nullable=False)
    authors = Column(JSON, nullable=False)
    abstract = Column(Text, nullable=False)
    categories = Column(JSON, nullable=False)
    published_date = Column(DateTime(timezone=True), nullable=False)
    pdf_url = Column(String, nullable=False)

    # Groups that may read this paper. "public" means everyone; an empty list, no one.
    # Changing it bumps ``version``, so the search index is brought up to date.
    allowed_groups = Column(JSON, nullable=False, default=lambda: ["public"], server_default='["public"]')

    # Parsed PDF content (added for comprehensive storage)
    raw_text = Column(Text, nullable=True)
    sections = Column(JSON, nullable=True)
    references = Column(JSON, nullable=True)

    # PDF processing metadata
    parser_used = Column(String, nullable=True)
    parser_metadata = Column(JSON, nullable=True)
    pdf_processed = Column(Boolean, default=False, nullable=False)
    pdf_processing_date = Column(DateTime(timezone=True), nullable=True)
    # Failed attempts since the last success. Papers stop being retried once this
    # reaches the configured limit, or immediately for permanent failures (e.g. a
    # PDF over the page limit), so they do not consume PDF capacity every run.
    pdf_attempts = Column(Integer, nullable=False, default=0, server_default="0")
    pdf_last_error = Column(Text, nullable=True)
    pdf_failed_permanently = Column(Boolean, nullable=False, default=False, server_default="false")

    # Timestamps (informational; never used to order versions, see ``version``)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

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
