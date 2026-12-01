"""Identify papers by arXiv ID without the version suffix.

Previously ``2401.00001v1`` and ``2401.00001v2`` were stored as two papers, so a
revision duplicated the paper in search. Papers are now keyed by the base ID,
with the latest seen revision in ``arxiv_version``.

Data migration, done in Python so it behaves the same on every database:
- for each base ID, keep the row with the highest version and delete the rest
  (an older revision is superseded; the kept row is re-parsed if needed);
- rename the kept row to the base ID and record its version;
- clear its ``indexed_version`` so it is re-indexed under the new ID. Indexing
  removes chunks stored under the old versioned ID.

Revision ID: 0003_versionless_arxiv_ids
Revises: 0002_index_watermark
"""

import logging
from collections import defaultdict

import sqlalchemy as sa
from alembic import op

from src.utils.arxiv_ids import split_version

revision = "0003_versionless_arxiv_ids"
down_revision = "0002_index_watermark"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

papers = sa.table(
    "papers",
    sa.column("id", sa.Uuid()),
    sa.column("arxiv_id", sa.String()),
    sa.column("arxiv_version", sa.Integer()),
    sa.column("indexed_version", sa.Integer()),
)


def upgrade() -> None:
    bind = op.get_bind()
    columns = {column["name"] for column in sa.inspect(bind).get_columns("papers")}
    if "arxiv_version" not in columns:
        with op.batch_alter_table("papers") as batch:
            batch.add_column(sa.Column("arxiv_version", sa.Integer(), nullable=True))

    rows_by_base = defaultdict(list)
    for row_id, arxiv_id in bind.execute(sa.select(papers.c.id, papers.c.arxiv_id)):
        base, version = split_version(arxiv_id)
        rows_by_base[base].append((version or 0, arxiv_id, row_id))

    renamed = deleted = 0
    for base, rows in rows_by_base.items():
        if all(arxiv_id == base for _, arxiv_id, _ in rows):
            continue  # already normalized
        rows.sort(reverse=True)  # highest version first; an unsuffixed row sorts last
        _, keep_id_str, keep_row = rows[0]
        superseded = [row_id for _, _, row_id in rows[1:]]
        if superseded:
            bind.execute(sa.delete(papers).where(papers.c.id.in_(superseded)))
            deleted += len(superseded)
        bind.execute(
            sa.update(papers)
            .where(papers.c.id == keep_row)
            .values(arxiv_id=base, arxiv_version=split_version(keep_id_str)[1], indexed_version=None)
        )
        renamed += 1

    if renamed or deleted:
        logger.info(f"Normalized {renamed} arXiv IDs, removed {deleted} superseded revision rows")


def downgrade() -> None:
    # The data change (merging revisions into one row) cannot be undone.
    with op.batch_alter_table("papers") as batch:
        batch.drop_column("arxiv_version")
