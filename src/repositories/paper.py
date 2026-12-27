from datetime import datetime
from typing import Collection, Dict, Iterator, List, Optional
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session
from src.models.paper import Paper
from src.schemas.arxiv.paper import PaperCreate


class PaperRepository:
    """Data access for papers.

    The repository never commits: the caller owns the transaction and decides its
    scope (e.g. one paper per transaction during ingestion, so one bad paper cannot
    take the rest of the batch down with it).

    Bulk UPDATEs use synchronize_session="fetch" so Paper objects already loaded in
    the session see the new values. Without it they keep stale attributes, and a
    later ORM change back to an old value (e.g. pdf_attempts -> 0 after a recorded
    failure) looks like no change and is silently not written.
    """

    def __init__(self, session: Session):
        self.session = session

    def create(self, paper: PaperCreate) -> Paper:
        db_paper = Paper(**paper.model_dump())
        self.session.add(db_paper)
        self.session.flush()
        return db_paper

    def get_by_arxiv_id(self, arxiv_id: str) -> Optional[Paper]:
        stmt = select(Paper).where(Paper.arxiv_id == arxiv_id)
        return self.session.scalar(stmt)

    def get_by_arxiv_ids(self, arxiv_ids: List[str]) -> Dict[str, Paper]:
        """Look up many papers in one query, keyed by arxiv_id (missing IDs are absent)."""
        if not arxiv_ids:
            return {}
        stmt = select(Paper).where(Paper.arxiv_id.in_(arxiv_ids))
        return {paper.arxiv_id: paper for paper in self.session.scalars(stmt)}

    def add_new(self, papers: List[PaperCreate]) -> List[Paper]:
        """Stage new papers for insertion. Does not commit; the caller owns the transaction."""
        db_papers = [Paper(**paper.model_dump()) for paper in papers]
        self.session.add_all(db_papers)
        return db_papers

    def get_by_id(self, paper_id: UUID) -> Optional[Paper]:
        stmt = select(Paper).where(Paper.id == paper_id)
        return self.session.scalar(stmt)

    def get_all(self, limit: int = 100, offset: int = 0) -> List[Paper]:
        stmt = select(Paper).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_count(self) -> int:
        stmt = select(func.count(Paper.id))
        return self.session.scalar(stmt) or 0

    def get_processed_papers(self, limit: int = 100, offset: int = 0) -> List[Paper]:
        """Get papers that have been successfully processed with PDF content."""
        stmt = (
            select(Paper)
            .where(Paper.pdf_processed.is_(True))
            .order_by(Paper.pdf_processing_date.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))

    def get_unprocessed_papers(self, limit: int = 100, offset: int = 0) -> List[Paper]:
        """Get papers that haven't been processed for PDF content yet."""
        stmt = select(Paper).where(Paper.pdf_processed.is_(False)).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_pdf_backlog(self, limit: int, max_attempts: int, exclude: Collection[UUID] = ()) -> List[Paper]:
        """Papers whose PDF still needs processing, newest first.

        Excludes permanent failures and papers that have failed ``max_attempts``
        times, so unfixable PDFs stop consuming the per-run PDF budget.
        """
        stmt = select(Paper).where(*_pdf_backlog_filter(max_attempts)).order_by(Paper.published_date.desc()).limit(limit)
        if exclude:
            stmt = stmt.where(Paper.id.not_in(exclude))
        return list(self.session.scalars(stmt))

    def count_pdf_backlog(self, max_attempts: int) -> int:
        """Number of papers ``get_pdf_backlog`` would still return."""
        return self.session.scalar(select(func.count(Paper.id)).where(*_pdf_backlog_filter(max_attempts))) or 0

    def count_pdf_given_up(self, max_attempts: int) -> int:
        """Papers whose PDF will not be retried: permanent failures or out of attempts."""
        stmt = select(func.count(Paper.id)).where(
            Paper.pdf_processed.is_(False),
            or_(Paper.pdf_failed_permanently.is_(True), Paper.pdf_attempts >= max_attempts),
        )
        return self.session.scalar(stmt) or 0

    def record_pdf_failure(self, paper_id: UUID, error: str, permanent: bool) -> None:
        """Count a failed PDF attempt.

        A bulk UPDATE, so ``version`` is not incremented: a failed attempt does not
        change the paper's content and must not trigger re-indexing.
        """
        stmt = (
            update(Paper)
            .where(Paper.id == paper_id)
            .values(
                pdf_attempts=Paper.pdf_attempts + 1,
                pdf_last_error=error[:2000],
                pdf_failed_permanently=Paper.pdf_failed_permanently | permanent,
                updated_at=Paper.updated_at,
            )
            .execution_options(synchronize_session="fetch")
        )
        self.session.execute(stmt)

    def get_papers_with_raw_text(self, limit: int = 100, offset: int = 0) -> List[Paper]:
        """Get papers that have raw text content stored."""
        stmt = select(Paper).where(Paper.raw_text.is_not(None)).order_by(Paper.pdf_processing_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_processing_stats(self) -> dict:
        """Get statistics about PDF processing status."""
        total_papers = self.get_count()

        # Count processed papers
        processed_stmt = select(func.count(Paper.id)).where(Paper.pdf_processed.is_(True))
        processed_papers = self.session.scalar(processed_stmt) or 0

        # Count papers with text
        text_stmt = select(func.count(Paper.id)).where(Paper.raw_text.is_not(None))
        papers_with_text = self.session.scalar(text_stmt) or 0

        return {
            "total_papers": total_papers,
            "processed_papers": processed_papers,
            "papers_with_text": papers_with_text,
            "processing_rate": (processed_papers / total_papers * 100) if total_papers > 0 else 0,
            "text_extraction_rate": (papers_with_text / processed_papers * 100) if processed_papers > 0 else 0,
        }

    def get_papers_pending_index(self, limit: int = 100) -> List[Paper]:
        """Papers whose current version is not in the search index yet.

        Pending means never indexed, or changed since it was last indexed. Papers
        that fail to index stay pending, so the next run retries them automatically.
        """
        stmt = (
            select(Paper)
            .where(or_(Paper.indexed_version.is_(None), Paper.version != Paper.indexed_version))
            .order_by(Paper.published_date.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def reset_index_watermark(self) -> int:
        """Mark every paper as needing (re)indexing, e.g. to rebuild the search index
        from PostgreSQL after a mapping or embedding-model change.

        A bulk UPDATE: ``version`` is unchanged, since the papers themselves did not
        change. Does not commit.

        :returns: Number of papers reset
        """
        stmt = (
            update(Paper)
            .where(Paper.indexed_version.is_not(None))
            .values(indexed_version=None, updated_at=Paper.updated_at)
            .execution_options(synchronize_session="fetch")
        )
        return self.session.execute(stmt).rowcount

    def iter_papers(self, batch_size: int = 200) -> Iterator[List[Paper]]:
        """Every paper, in batches ordered by id (keyset pagination: stable while
        rows change, and never loads the whole table at once)."""
        last_id = None
        while True:
            stmt = select(Paper).order_by(Paper.id).limit(batch_size)
            if last_id is not None:
                stmt = stmt.where(Paper.id > last_id)
            batch = list(self.session.scalars(stmt))
            if not batch:
                return
            yield batch
            last_id = batch[-1].id

    def replace_index_watermarks(self, indexed_versions: Dict[UUID, int]) -> None:
        """Set every paper's watermark to the version in ``indexed_versions`` (or
        none), e.g. after swapping in a rebuilt index that holds exactly those
        versions. Papers that changed meanwhile, or are missing, become pending.

        Bulk UPDATEs: row versions are not incremented. Does not commit.
        """
        self.session.execute(
            update(Paper).values(indexed_version=None, updated_at=Paper.updated_at).execution_options(synchronize_session="fetch")
        )
        # Most papers share a few version numbers: one UPDATE per version and 1,000 ids.
        by_version: Dict[int, List[UUID]] = {}
        for paper_id, version in indexed_versions.items():
            by_version.setdefault(version, []).append(paper_id)
        for version, ids in by_version.items():
            for start in range(0, len(ids), 1000):
                self.session.execute(
                    update(Paper)
                    .where(Paper.id.in_(ids[start : start + 1000]))
                    .values(indexed_version=version, updated_at=Paper.updated_at)
                    .execution_options(synchronize_session="fetch")
                )

    def count_pending_index(self) -> int:
        stmt = select(func.count(Paper.id)).where(or_(Paper.indexed_version.is_(None), Paper.version != Paper.indexed_version))
        return self.session.scalar(stmt) or 0

    def mark_indexed(self, paper_id: UUID, indexed_version: int) -> bool:
        """Record that ``version == indexed_version`` of the paper is indexed.

        The update is conditional on the row still being at that version: if the
        paper changed while it was being indexed, nothing is marked and it stays
        pending, so the newer version is indexed on the next run (no lost update).

        This is a bulk UPDATE, so it does not increment ``version`` itself; recording
        that a version was indexed is not a change to the paper.

        Does not commit; the caller owns the transaction.

        :returns: True if the paper was marked, False if it changed in the meantime
        """
        stmt = (
            update(Paper)
            .where(Paper.id == paper_id, Paper.version == indexed_version)
            # Keep updated_at as is: the column's onupdate hook would otherwise
            # record bookkeeping as if the paper's content had changed.
            .values(indexed_version=indexed_version, updated_at=Paper.updated_at)
            .execution_options(synchronize_session="fetch")
        )
        return self.session.execute(stmt).rowcount == 1

    def update(self, paper: Paper) -> Paper:
        self.session.add(paper)
        self.session.flush()
        return paper

    def upsert(self, paper_create: PaperCreate) -> Paper:
        """Insert the paper, or update the existing row with the same arxiv_id.

        Concurrent writers are guarded by the unique constraint on arxiv_id (a racing
        insert fails with IntegrityError) and by the row version (a racing update
        fails with StaleDataError); callers roll back that paper and retry later.
        """
        existing_paper = self.get_by_arxiv_id(paper_create.arxiv_id)
        if existing_paper:
            for key, value in paper_create.model_dump(exclude_unset=True).items():
                setattr(existing_paper, key, value)
            return self.update(existing_paper)
        return self.create(paper_create)


def _pdf_backlog_filter(max_attempts: int) -> tuple:
    """Conditions for a paper whose PDF still needs (and may still get) processing."""
    return (
        Paper.pdf_processed.is_(False),
        Paper.pdf_failed_permanently.is_(False),
        Paper.pdf_attempts < max_attempts,
    )
