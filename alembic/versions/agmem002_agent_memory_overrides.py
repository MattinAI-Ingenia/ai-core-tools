"""Per-agent memory overrides: agent_memories.recall_k, agent_memories.write_every_n_turns.

Both columns are nullable: NULL means the link inherits the memory's value.

Revision ID: agmem002
Revises: agmem001

Downgrade: drops the two columns and their CHECK constraints (no data is lost: the
inherited values remain on the memory).

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem002"
down_revision = "agmem001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("agent_memories",
                  sa.Column("recall_k", sa.Integer(), nullable=True))
    op.add_column("agent_memories",
                  sa.Column("write_every_n_turns", sa.Integer(), nullable=True))
    op.create_check_constraint("ck_agent_memory_recall_k", "agent_memories",
                               "recall_k IS NULL OR recall_k BETWEEN 1 AND 20")
    op.create_check_constraint("ck_agent_memory_write_every_n_turns", "agent_memories",
                               "write_every_n_turns IS NULL OR write_every_n_turns BETWEEN 1 AND 100")


def downgrade():
    op.drop_constraint("ck_agent_memory_write_every_n_turns", "agent_memories", type_="check")
    op.drop_constraint("ck_agent_memory_recall_k", "agent_memories", type_="check")
    op.drop_column("agent_memories", "write_every_n_turns")
    op.drop_column("agent_memories", "recall_k")
