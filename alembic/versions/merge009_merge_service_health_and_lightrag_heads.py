"""merge service-failure health (silohealth001) with the lightrag head (merge008)

Revision ID: merge009
Revises: merge008, silohealth001
Create Date: 2026-12-03

"""

# revision identifiers, used by Alembic.
revision = 'merge009'
down_revision = ('merge008', 'silohealth001')
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
