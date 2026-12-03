"""Memory link access: Memory.default_access, agent_memories.access.

Memory.default_access is NOT NULL (default 'read_write'); agent_memories.access is
nullable: NULL means the link inherits the memory's default_access. Existing rows end
up with read_write / NULL, so behaviour does not change.

Revision ID: agmem005
Revises: agmem004

Downgrade: drops the two columns and their CHECK constraints (only the access
settings are lost).

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem005"
down_revision = "agmem004"
branch_labels = None
depends_on = None


def upgrade():
    # Constant default: no table rewrite on PostgreSQL >= 11.
    op.add_column("Memory",
                  sa.Column("default_access", sa.String(10), nullable=False,
                            server_default="read_write"))
    op.add_column("agent_memories",
                  sa.Column("access", sa.String(10), nullable=True))
    op.create_check_constraint("ck_memory_default_access", "Memory",
                               "default_access IN ('read','write','read_write')")
    op.create_check_constraint("ck_agent_memory_access", "agent_memories",
                               "access IS NULL OR access IN ('read','write','read_write')")


def downgrade():
    op.drop_constraint("ck_agent_memory_access", "agent_memories", type_="check")
    op.drop_constraint("ck_memory_default_access", "Memory", type_="check")
    op.drop_column("agent_memories", "access")
    op.drop_column("Memory", "default_access")
