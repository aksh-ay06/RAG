"""Store timestamps as timezone-aware (TIMESTAMP WITH TIME ZONE).

The columns were naive while the application wrote UTC-aware values, so the
offset was silently dropped and comparisons mixed naive and aware datetimes.
Existing values were written in UTC, so they are reinterpreted as UTC.

PostgreSQL only: SQLite has no timestamp types to convert.

Revision ID: 0005_timezone_aware_timestamps
Revises: 0004_pdf_attempts
"""

from alembic import op

revision = "0005_timezone_aware_timestamps"
down_revision = "0004_pdf_attempts"
branch_labels = None
depends_on = None

TIMESTAMP_COLUMNS = ("published_date", "pdf_processing_date", "created_at", "updated_at")


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for column in TIMESTAMP_COLUMNS:
        op.execute(
            f'ALTER TABLE papers ALTER COLUMN "{column}" TYPE TIMESTAMP WITH TIME ZONE '
            f"USING \"{column}\" AT TIME ZONE 'UTC'"
        )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for column in TIMESTAMP_COLUMNS:
        op.execute(
            f'ALTER TABLE papers ALTER COLUMN "{column}" TYPE TIMESTAMP WITHOUT TIME ZONE '
            f"USING \"{column}\" AT TIME ZONE 'UTC'"
        )
