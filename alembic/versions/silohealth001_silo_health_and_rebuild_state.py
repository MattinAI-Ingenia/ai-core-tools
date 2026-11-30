"""Silo service-failure health and rebuild state.

Silo.last_error / last_error_at record the last structural failure of the silo itself
(e.g. an inconsistent LightRAG index), cleared on the next successful query.
Silo.rebuild_state / rebuild_progress track an in-flight vector rebuild (see
LightRagRebuildService): 'running' blocks concurrent rebuilds, progress keeps the
{stage, done, total} JSON for the UI. All columns nullable: existing silos keep NULL.
"""

from alembic import op
import sqlalchemy as sa

revision = "silohealth001"
down_revision = "merge007"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("Silo", sa.Column("last_error", sa.Text(), nullable=True))
    op.add_column("Silo", sa.Column("last_error_at", sa.DateTime(), nullable=True))
    op.add_column("Silo", sa.Column("rebuild_state", sa.String(16), nullable=True))
    op.add_column("Silo", sa.Column("rebuild_progress", sa.Text(), nullable=True))


def downgrade():
    op.drop_column("Silo", "rebuild_progress")
    op.drop_column("Silo", "rebuild_state")
    op.drop_column("Silo", "last_error_at")
    op.drop_column("Silo", "last_error")
