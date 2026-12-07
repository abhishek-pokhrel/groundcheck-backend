"""initial schema (documents, document_chunks, checks, claims)

Revision ID: 0001
Revises:
"""
from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

SQL = Path(__file__).resolve().parents[2] / "supabase" / "migrations" / "0001_init.sql"


def upgrade() -> None:
    op.get_bind().exec_driver_sql(SQL.read_text())


def downgrade() -> None:
    op.execute(
        "drop table if exists public.claims, public.checks, "
        "public.document_chunks, public.documents cascade"
    )
