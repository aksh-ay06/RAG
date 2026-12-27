"""Record which groups may read each paper.

Existing papers become readable by everyone ("public"), which is how they behaved
before. The search index also needs the new field: run the arxiv_reindex_all DAG with
recreate_index after this migration.

Revision ID: 0007_allowed_groups
Revises: 0006_arxiv_updated_at
"""

import sqlalchemy as sa
from alembic import op

revision = "0007_allowed_groups"
down_revision = "0006_arxiv_updated_at"
branch_labels = None
depends_on = None


def upgrade() -> None:
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("papers")}
    if "allowed_groups" not in existing:
        with op.batch_alter_table("papers") as batch:
            batch.add_column(sa.Column("allowed_groups", sa.JSON(), nullable=False, server_default='["public"]'))


def downgrade() -> None:
    with op.batch_alter_table("papers") as batch:
        batch.drop_column("allowed_groups")
