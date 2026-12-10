"""Round-trip test of the `agmem007` migration (Memory.context_turns).

Same ephemeral-database + real `alembic` CLI pattern as test_agmem005_migration.py.

Requires: the `db_test` docker-compose service on port 5433.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import psycopg2
import pytest
import sqlalchemy.exc
from sqlalchemy import create_engine, inspect, text

REPO_ROOT = Path(__file__).resolve().parents[2]

# Inside a test container the DB is not on localhost: override with TEST_DB_HOST.
DB_HOST = os.environ.get("TEST_DB_HOST", "localhost")
DB_PORT = "5433"
DB_SUPERUSER = "test_user"
DB_SUPERUSER_PASSWORD = "test_pass"  # pragma: allowlist secret
MAINTENANCE_DB = "test_db"
EPHEMERAL_DB_NAME = "mattin_test_agmem007_round_trip"
PARENT_REVISION = "pgvidx001"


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


def _columns(conn, table):
    return {c["name"] for c in inspect(conn).get_columns(table)}


def _check_names(conn, table):
    return {c["name"] for c in inspect(conn).get_check_constraints(table)}


def _add_memory(engine, app_id, emb, name):
    with engine.begin() as conn:
        conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, :n, 'open', :e, 'p')"), {"a": app_id, "n": name, "e": emb})


def _context_turns(engine):
    with engine.connect() as conn:
        return conn.execute(text('SELECT name, context_turns FROM "Memory" ORDER BY name')).all()


def test_agmem007_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    with ephemeral_db.begin() as conn:
        app_id = conn.execute(text(
            "INSERT INTO \"App\" (name, slug) VALUES ('mem app', 'mem-app') RETURNING app_id")).scalar_one()
        emb = conn.execute(text(
            'INSERT INTO embedding_service (name, provider, description, app_id) '
            "VALUES ('e', 'OpenAI', 'm', :a) RETURNING service_id"), {"a": app_id}).scalar_one()
    _add_memory(ephemeral_db, app_id, emb, "m")
    _alembic_ok("upgrade", "agmem007")

    # an existing memory gets the previous fixed value (2); so does a new one that omits the column
    _add_memory(ephemeral_db, app_id, emb, "m2")
    assert _context_turns(ephemeral_db) == [("m", 2), ("m2", 2)]

    # CHECK 0-10 and NOT NULL
    for value in (-1, 11, None):
        with pytest.raises(sqlalchemy.exc.IntegrityError):
            with ephemeral_db.begin() as conn:
                conn.execute(text('UPDATE "Memory" SET context_turns = :v'), {"v": value})
    for value in (0, 10, 2):
        with ephemeral_db.begin() as conn:
            conn.execute(text('UPDATE "Memory" SET context_turns = :v'), {"v": value})

    # downgrade drops the column and its check and keeps the memories; upgrading again restores the default
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert "context_turns" not in _columns(conn, "Memory")
        assert "ck_memory_context_turns" not in _check_names(conn, "Memory")
        assert conn.execute(text('SELECT name FROM "Memory" ORDER BY name')).scalars().all() == ["m", "m2"]
    _alembic_ok("upgrade", "agmem007")
    assert _context_turns(ephemeral_db) == [("m", 2), ("m2", 2)]
