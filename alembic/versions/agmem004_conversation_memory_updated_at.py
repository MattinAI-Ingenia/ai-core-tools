"""Last memory change of a conversation: Conversation.memory_updated_at.

Set by the memory extraction when it writes facts; the playground polls it to show a "memory updated" badge.

Revision ID: agmem004
Revises: agmem003

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem004"
down_revision = "agmem003"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("Conversation", sa.Column("memory_updated_at", sa.DateTime(timezone=True), nullable=True))


def downgrade():
    op.drop_column("Conversation", "memory_updated_at")
