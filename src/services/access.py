"""Change who can read a paper.

    python -m src.services.access 2401.00001 research legal   # only these groups
    python -m src.services.access 2401.00001 public           # everyone
    python -m src.services.access 2401.00001 --nobody
"""

import argparse
import logging
from typing import Iterable, List

from sqlalchemy.orm import Session
from src.config import Settings, get_settings
from src.exceptions import PaperNotFound
from src.repositories.paper import PaperRepository
from src.services.cache.factory import bump_corpus_generation
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)


def set_paper_access(
    session: Session, opensearch: OpenSearchClient, settings: Settings, arxiv_id: str, groups: Iterable[str]
) -> List[str]:
    """Save the groups, apply them to the live index, and drop cached answers.

    The database is written first: if a later step fails, this raises and the paper stays
    pending, so the next indexing run applies the change. It stays pending on success too,
    because an indexing run already under way may still write the old groups.

    :raises PaperNotFound: if there is no such paper
    """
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
