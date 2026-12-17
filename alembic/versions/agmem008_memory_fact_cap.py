"""Memory fact cap: Memory.max_facts and Memory.cap_strategy.

`max_facts` INTEGER NULL (NULL = no cap), CHECK 10-1000. `cap_strategy` VARCHAR(20) NOT NULL, default
'oldest', CHECK in ('oldest','least_useful','least_recalled'). Existing memories end up with NULL / 'oldest':
no cap and no change of behaviour.

Revision ID: agmem008
Revises: agmem007

Downgrade: drops both CHECK constraints and both columns. The `last_seen_at` metadata already written on
facts stays; the previous code ignores it.

lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem008"
down_revision = "agmem007"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("Memory", sa.Column("max_facts", sa.Integer(), nullable=True))
    # Constant default: no table rewrite on PostgreSQL >= 11.
    op.add_column("Memory", sa.Column("cap_strategy", sa.String(20), nullable=False, server_default="oldest"))
    op.create_check_constraint("ck_memory_max_facts", "Memory", "max_facts IS NULL OR max_facts BETWEEN 10 AND 1000")
    op.create_check_constraint(
        "ck_memory_cap_strategy", "Memory", "cap_strategy IN ('oldest','least_useful','least_recalled')"
    )


def downgrade():
    op.drop_constraint("ck_memory_cap_strategy", "Memory", type_="check")
    op.drop_constraint("ck_memory_max_facts", "Memory", type_="check")
    op.drop_column("Memory", "cap_strategy")
    op.drop_column("Memory", "max_facts")
