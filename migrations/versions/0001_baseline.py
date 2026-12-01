"""Baseline: the papers table as created by the old create_all startup.

Databases created before Alembic already have this table, so it is only created
when missing. That lets existing deployments adopt migrations without a manual
``alembic stamp``.

Revision ID: 0001_baseline
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("papers"):
        return

    op.create_table(
        "papers",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("arxiv_id", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("authors", sa.JSON(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("categories", sa.JSON(), nullable=False),
        sa.Column("published_date", sa.DateTime(), nullable=False),
        sa.Column("pdf_url", sa.String(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("sections", sa.JSON(), nullable=True),
        sa.Column("references", sa.JSON(), nullable=True),
        sa.Column("parser_used", sa.String(), nullable=True),
        sa.Column("parser_metadata", sa.JSON(), nullable=True),
        sa.Column("pdf_processed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("pdf_processing_date", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_papers_arxiv_id", "papers", ["arxiv_id"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_papers_arxiv_id", table_name="papers")
    op.drop_table("papers")
