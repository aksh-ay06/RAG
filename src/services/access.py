"""Change who can read a paper.

    python -m src.services.access 2401.00001 research legal   # only these groups
    python -m src.services.access 2401.00001 public           # everyone
    python -m src.services.access 2401.00001 --nobody
"""

import argparse
import logging
from contextlib import contextmanager
from typing import Dict, Iterable, Iterator, List
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.orm import Session
from src.config import Settings, get_settings
from src.exceptions import PaperNotFound
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.services.cache.factory import bump_corpus_generation
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

# Arbitrary constant, different from the migration lock in migrations/env.py.
_ACCESS_LOCK_ID = 7_316_205


@contextmanager
def access_lock(session: Session) -> Iterator[None]:
    """Let one process at a time change paper groups in the search index.

    Held on a connection of its own, because the caller may commit while holding it. Enter
    it with no uncommitted changes in ``session``: PostgreSQL cannot see a deadlock between
    this lock on one connection and row locks on another.
    """
    engine = session.get_bind()
    if engine.dialect.name != "postgresql":  # tests on SQLite have a single writer
        yield
        return
    with engine.connect() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _ACCESS_LOCK_ID})
        yield  # released when the connection closes, also after a crash


def apply_current_groups(session: Session, opensearch: OpenSearchClient, written: Dict[UUID, List[str]]) -> int:
    """Correct papers whose groups changed after they were read for indexing.

    Call it with ``access_lock`` held, after writing chunks. A change made before that is in
    the database and corrected here; a later one updates the written chunks itself.

    :param written: the groups each paper was indexed with
    :returns: Number of papers corrected
    """
    ids = list(written)
    corrected = 0
    for start in range(0, len(ids), 1000):
        # Columns, not Paper objects: those may still hold the values read before the change.
        rows = session.execute(
            select(Paper.id, Paper.arxiv_id, Paper.allowed_groups).where(Paper.id.in_(ids[start : start + 1000]))
        )
        for paper_id, arxiv_id, groups in rows.all():
            if set(groups or []) != set(written[paper_id] or []):
                opensearch.set_paper_groups(arxiv_id, groups or [])
                corrected += 1
    if corrected:
        logger.info(f"Applied access changes made during indexing to {corrected} papers")
    return corrected


def set_paper_access(
    session: Session, opensearch: OpenSearchClient, settings: Settings, arxiv_id: str, groups: Iterable[str]
) -> List[str]:
    """Save the groups, apply them to the live index, and drop cached answers.

    The database is written first: if a later step fails, this raises and the paper stays
    pending, so the next indexing run applies the change. An indexing run or rebuild already
    under way corrects the groups it wrote (see ``apply_current_groups``).

    :raises PaperNotFound: if there is no such paper
    """
    with access_lock(session):
        paper = PaperRepository(session).get_by_arxiv_id(arxiv_id)
        if paper is None:
            raise PaperNotFound(f"No paper {arxiv_id}")
        paper.allowed_groups = sorted({group.strip() for group in groups if group.strip()})
        session.commit()
        updated = opensearch.set_paper_groups(arxiv_id, paper.allowed_groups)

    if not bump_corpus_generation(settings):
        logger.warning("Answers cached before this change may be served until they expire")
    logger.info(f"{arxiv_id} is now readable by {paper.allowed_groups or 'no one'} ({updated} chunks updated)")
    return paper.allowed_groups


def main() -> None:
    from src.db.factory import make_database
    from src.services.opensearch.factory import make_opensearch_client

    parser = argparse.ArgumentParser(description="Change which groups can read a paper")
    parser.add_argument("arxiv_id")
    parser.add_argument("groups", nargs="*", help='group names; "public" means everyone')
    parser.add_argument("--nobody", action="store_true", help="hide the paper from everyone")
    args = parser.parse_args()
    if bool(args.groups) == args.nobody:
        parser.error("give at least one group, or --nobody")

    logging.basicConfig(level=logging.INFO)
    database = make_database()
    try:
        with database.get_session() as session:
            set_paper_access(session, make_opensearch_client(), get_settings(), args.arxiv_id, args.groups)
    finally:
        database.teardown()


if __name__ == "__main__":
    main()
