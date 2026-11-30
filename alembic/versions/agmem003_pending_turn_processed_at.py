"""Pending turns kept as extraction context: memory_pending_turn.processed_at.

NULL = pending extraction. Set = already processed; the row is kept only as context for the next
extraction (the 2 most recent rows of the group after a successful extraction).

Revision ID: agmem003
Revises: agmem002

Downgrade: deletes the rows with processed_at IS NOT NULL (they are already-extracted context, so
the old code would otherwise re-extract them) and drops the column.

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem003"
down_revision = "agmem002"
branch_labels = None
depends_on = None


def upgrade():
    # No index: the filter always follows the (conversation_id, memory_id) prefix of
    # ix_memory_pending_turn_conv_mem.
    op.add_column("memory_pending_turn",
                  sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True))


def downgrade():
    t = sa.table("memory_pending_turn", sa.column("processed_at"))
    op.execute(t.delete().where(t.c.processed_at.isnot(None)))
    op.drop_column("memory_pending_turn", "processed_at")
