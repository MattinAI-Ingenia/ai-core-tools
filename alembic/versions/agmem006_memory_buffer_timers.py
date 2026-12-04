"""Memory buffer timers: idle_flush_hours, context_retention_days.

Adds Memory.idle_flush_hours (NOT NULL, default 1, 0-48; 0 = off) and
Memory.context_retention_days (NOT NULL, default 7, 3-365), plus the same two
columns on agent_memories, nullable (NULL = the link inherits the memory's value).
Existing memories end up with 1 and 7, so the buffer sweep becomes active for them
(intended); existing links stay NULL.

Revision ID: agmem006
Revises: pgvidx001

Downgrade: drops the four columns and their CHECK constraints (only these
settings are lost).

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem006"
down_revision = "pgvidx001"
branch_labels = None
depends_on = None


def upgrade():
    # Constant defaults: no table rewrite on PostgreSQL >= 11.
    op.add_column("Memory", sa.Column("idle_flush_hours", sa.Integer(), nullable=False,
                                      server_default=sa.text("1")))
    op.add_column("Memory", sa.Column("context_retention_days", sa.Integer(), nullable=False,
                                      server_default=sa.text("7")))
    op.add_column("agent_memories", sa.Column("idle_flush_hours", sa.Integer(), nullable=True))
    op.add_column("agent_memories", sa.Column("context_retention_days", sa.Integer(), nullable=True))
    op.create_check_constraint("ck_memory_idle_flush_hours", "Memory",
                               "idle_flush_hours BETWEEN 0 AND 48")
    op.create_check_constraint("ck_memory_context_retention_days", "Memory",
                               "context_retention_days BETWEEN 3 AND 365")
    op.create_check_constraint("ck_agent_memory_idle_flush_hours", "agent_memories",
                               "idle_flush_hours IS NULL OR idle_flush_hours BETWEEN 0 AND 48")
    op.create_check_constraint("ck_agent_memory_context_retention_days", "agent_memories",
                               "context_retention_days IS NULL OR context_retention_days BETWEEN 3 AND 365")


def downgrade():
    op.drop_constraint("ck_agent_memory_context_retention_days", "agent_memories", type_="check")
    op.drop_constraint("ck_agent_memory_idle_flush_hours", "agent_memories", type_="check")
    op.drop_constraint("ck_memory_context_retention_days", "Memory", type_="check")
    op.drop_constraint("ck_memory_idle_flush_hours", "Memory", type_="check")
    op.drop_column("agent_memories", "context_retention_days")
    op.drop_column("agent_memories", "idle_flush_hours")
    op.drop_column("Memory", "context_retention_days")
    op.drop_column("Memory", "idle_flush_hours")
