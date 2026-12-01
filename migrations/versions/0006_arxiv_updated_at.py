"""Record when the stored arXiv revision was submitted.

Lets ingestion detect revisions by arXiv's <updated> date as well as by the
version suffix, which the API documentation does not guarantee in entry IDs.

Revision ID: 0006_arxiv_updated_at
Revises: 0005_timezone_aware_timestamps
"""

import sqlalchemy as sa
from alembic import op

revision = "0006_arxiv_updated_at"
down_revision = "0005_timezone_aware_timestamps"
branch_labels = None
depends_on = None


def upgrade() -> None:
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("papers")}
    if "arxiv_updated_at" not in existing:
        with op.batch_alter_table("papers") as batch:
            batch.add_column(sa.Column("arxiv_updated_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("papers") as batch:
        batch.drop_column("arxiv_updated_at")
