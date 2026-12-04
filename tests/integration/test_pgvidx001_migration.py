"""Round-trip test of the `pgvidx001` migration (collection_id index on langchain_pg_embedding).

Same ephemeral-database + real `alembic` CLI pattern as test_agmem005_migration.py.

Requires: the `db_test` docker-compose service on port 5433 (pgvector image).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import psycopg2
import pytest
from sqlalchemy import create_engine, text

REPO_ROOT = Path(__file__).resolve().parents[2]

DB_HOST = os.environ.get("TEST_DB_HOST", "localhost")
DB_PORT = "5433"
DB_SUPERUSER = "test_user"
DB_SUPERUSER_PASSWORD = "test_pass"  # pragma: allowlist secret
MAINTENANCE_DB = "test_db"
EPHEMERAL_DB_NAME = "mattin_test_pgvidx001_round_trip"
PARENT_REVISION = "agmem005"
INDEX = "ix_langchain_pg_embedding_collection_id"

# Exact DDL of langchain-postgres 0.0.17 (what the library creates).
LANGCHAIN_DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE langchain_pg_collection (uuid UUID NOT NULL, name VARCHAR NOT NULL, cmetadata JSON,
  PRIMARY KEY (uuid), UNIQUE (name));
CREATE TABLE langchain_pg_embedding (id VARCHAR NOT NULL, collection_id UUID, embedding VECTOR, document VARCHAR,
  cmetadata JSONB, PRIMARY KEY (id), FOREIGN KEY(collection_id) REFERENCES langchain_pg_collection (uuid) ON DELETE CASCADE);
"""


def _admin_connection():
    conn = psycopg2.connect(
        host=DB_HOST, port=DB_PORT, user=DB_SUPERUSER, password=DB_SUPERUSER_PASSWORD, dbname=MAINTENANCE_DB
    )
    conn.autocommit = True
    return conn


def _drop_ephemeral_db() -> None:
    conn = _admin_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(f'DROP DATABASE IF EXISTS "{EPHEMERAL_DB_NAME}" WITH (FORCE)')
    finally:
        conn.close()


def _create_ephemeral_db() -> None:
    _drop_ephemeral_db()
    conn = _admin_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{EPHEMERAL_DB_NAME}"')
    finally:
        conn.close()


def _run_alembic(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(
        DATABASE_USER=DB_SUPERUSER,
        DATABASE_PASSWORD=DB_SUPERUSER_PASSWORD,
        DATABASE_HOST=DB_HOST,
        DATABASE_PORT=DB_PORT,
        DATABASE_NAME=EPHEMERAL_DB_NAME,
    )
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=300,
    )


def _alembic_ok(*args: str) -> None:
    result = _run_alembic(*args)
    assert result.returncode == 0, (
        f"alembic {' '.join(args)} failed (rc={result.returncode}).\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


@pytest.fixture
def ephemeral_db():
    _create_ephemeral_db()
    engine = None
    try:
        url = f"postgresql://{DB_SUPERUSER}:{DB_SUPERUSER_PASSWORD}@{DB_HOST}:{DB_PORT}/{EPHEMERAL_DB_NAME}"
        engine = create_engine(url, pool_pre_ping=True)
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        _drop_ephemeral_db()


def _index_valid(engine):
    """None = no index, True = valid, False = INVALID."""
    with engine.connect() as conn:
        return conn.execute(text(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = :n"),
            {"n": INDEX}).scalar()


def _create_langchain_tables(engine):
    with engine.begin() as conn:
        conn.execute(text(LANGCHAIN_DDL))


def test_pgvidx001_without_langchain_table_is_a_noop(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _alembic_ok("upgrade", "pgvidx001")
    assert _index_valid(ephemeral_db) is None
    _alembic_ok("downgrade", PARENT_REVISION)


def test_pgvidx001_round_trip_with_langchain_table(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _create_langchain_tables(ephemeral_db)
    _alembic_ok("upgrade", "pgvidx001")
    assert _index_valid(ephemeral_db) is True
    _alembic_ok("downgrade", PARENT_REVISION)
    assert _index_valid(ephemeral_db) is None
    _alembic_ok("upgrade", "pgvidx001")
    assert _index_valid(ephemeral_db) is True


def test_fresh_install_gets_the_index_on_the_first_pgvector_use(ephemeral_db, monkeypatch):
    """Fresh install: the migrations run before langchain-postgres creates its tables, so pgvidx001 does nothing;
    the first real PGVector use creates the tables and, right after, the index."""
    from types import SimpleNamespace

    from langchain_core.embeddings import FakeEmbeddings

    import tools.vector_stores.pgvector_store as pgvector_store

    _alembic_ok("upgrade", "pgvidx001")
    with ephemeral_db.connect() as conn:
        assert conn.execute(text("SELECT to_regclass('langchain_pg_embedding')")).scalar() is None

    monkeypatch.setattr(pgvector_store, "get_embeddings_model", lambda service: FakeEmbeddings(size=8))
    store = pgvector_store.PGVectorStore(SimpleNamespace(engine=ephemeral_db))
    store._get_vector_store("silo_fresh_install")

    assert _index_valid(ephemeral_db) is True
    assert store._collection_index_ready is True


def test_pgvidx001_replaces_an_invalid_index(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _create_langchain_tables(ephemeral_db)
    with ephemeral_db.begin() as conn:
        conn.execute(text(f"CREATE INDEX {INDEX} ON langchain_pg_embedding (collection_id)"))
        conn.execute(text(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = '{INDEX}'::regclass"))
    assert _index_valid(ephemeral_db) is False
    _alembic_ok("upgrade", "pgvidx001")
    assert _index_valid(ephemeral_db) is True
