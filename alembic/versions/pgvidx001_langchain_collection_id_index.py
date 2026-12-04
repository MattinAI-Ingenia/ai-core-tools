"""PGVector: B-tree index on langchain_pg_embedding(collection_id).

langchain-postgres creates its tables without an index on collection_id, so every per-collection query
(similarity search, filtered deletes, counts, the shared-memory neighbour scan) reads the whole table.

The langchain tables are created by the library, not by Alembic: when the table does not exist yet (fresh
install) this migration does nothing and PGVectorStore._ensure_collection_index creates the index when the
table appears (backend/tools/vector_stores/pgvector_store.py, COLLECTION_ID_INDEX: keep the name in sync).

CREATE INDEX CONCURRENTLY does not block reads or writes and cannot run in a transaction (autocommit_block).
A failed concurrent build leaves an INVALID index with the same name: it is dropped first.
lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT); on a lock timeout rerun with a larger value.

Downgrade drops the index.

Revision ID: pgvidx001
Revises: agmem005
"""

from alembic import op
import sqlalchemy as sa

revision = "pgvidx001"
down_revision = "agmem005"
branch_labels = None
depends_on = None

INDEX = "ix_langchain_pg_embedding_collection_id"


def upgrade():
    bind = op.get_bind()
    if bind.execute(sa.text("SELECT to_regclass('langchain_pg_embedding')")).scalar() is None:
        return
    with op.get_context().autocommit_block():
        valid = bind.execute(
            sa.text("SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = :n"),
            {"n": INDEX},
        ).scalar()
        if valid is False:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX}")
        op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX} ON langchain_pg_embedding (collection_id)")


def downgrade():
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX}")
