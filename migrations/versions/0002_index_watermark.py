"""Row version counter and search index watermark.

``version`` is incremented by the ORM on every update; ``indexed_version`` is the
version last written to OpenSearch. Databases that ran the interim startup patch
may already have these columns, and possibly the short-lived timestamp-based
``indexed_updated_at``, which is dropped.

Revision ID: 0002_index_watermark
Revises: 0001_baseline
"""

import sqlalchemy as sa
from alembic import op

revision = "0002_index_watermark"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def _columns() -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns("papers")}


def upgrade() -> None:
    existing = _columns()
    with op.batch_alter_table("papers") as batch:
        if "version" not in existing:
            batch.add_column(sa.Column("version", sa.Integer(), nullable=False, server_default="1"))
        if "indexed_version" not in existing:
            batch.add_column(sa.Column("indexed_version", sa.Integer(), nullable=True))
        if "indexed_updated_at" in existing:
            batch.drop_column("indexed_updated_at")


def downgrade() -> None:
    with op.batch_alter_table("papers") as batch:
        batch.drop_column("indexed_version")
        batch.drop_column("version")
