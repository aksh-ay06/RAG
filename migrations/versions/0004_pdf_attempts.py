"""Track PDF processing attempts so permanent failures stop being retried.

Revision ID: 0004_pdf_attempts
Revises: 0003_versionless_arxiv_ids
"""

import sqlalchemy as sa
from alembic import op

revision = "0004_pdf_attempts"
down_revision = "0003_versionless_arxiv_ids"
branch_labels = None
depends_on = None


def upgrade() -> None:
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("papers")}
    with op.batch_alter_table("papers") as batch:
        if "pdf_attempts" not in existing:
            batch.add_column(sa.Column("pdf_attempts", sa.Integer(), nullable=False, server_default="0"))
        if "pdf_last_error" not in existing:
            batch.add_column(sa.Column("pdf_last_error", sa.Text(), nullable=True))
        if "pdf_failed_permanently" not in existing:
            batch.add_column(sa.Column("pdf_failed_permanently", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    with op.batch_alter_table("papers") as batch:
        batch.drop_column("pdf_failed_permanently")
        batch.drop_column("pdf_last_error")
        batch.drop_column("pdf_attempts")
