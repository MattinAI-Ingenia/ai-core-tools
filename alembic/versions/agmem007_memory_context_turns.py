"""Memory.context_turns: processed turns kept as extraction context (per conversation and silo key).

NOT NULL, default 2 (the previous fixed value), CHECK 0-10 (0 = no context). Existing memories end up
with 2, so behaviour does not change.

Revision ID: agmem007
Revises: pgvidx001

The id agmem006 belonged to an unreleased revision that was deleted; it is not reused, so a database
that applied it fails loudly ("Can't locate revision") instead of silently missing this column.

Downgrade: drops the column and its CHECK constraint (only the setting is lost; context rows stay).

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem007"
down_revision = "pgvidx001"
branch_labels = None
depends_on = None


def upgrade():
    # Constant default: no table rewrite on PostgreSQL >= 11.
    op.add_column("Memory", sa.Column("context_turns", sa.Integer(), nullable=False, server_default="2"))
    op.create_check_constraint("ck_memory_context_turns", "Memory", "context_turns BETWEEN 0 AND 10")


def downgrade():
    op.drop_constraint("ck_memory_context_turns", "Memory", type_="check")
    op.drop_column("Memory", "context_turns")
