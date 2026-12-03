"""Round-trip test of the `agmem005` migration (memory link access).

Same ephemeral-database + real `alembic` CLI pattern as test_agmem003_migration.py.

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
EPHEMERAL_DB_NAME = "mattin_test_agmem005_round_trip"
PARENT_REVISION = "agmem004"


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


def _seed(engine):
    with engine.begin() as conn:
        app_id = conn.execute(text(
            "INSERT INTO \"App\" (name, slug) VALUES ('mem app', 'mem-app') RETURNING app_id")).scalar_one()
        emb = conn.execute(text(
            'INSERT INTO embedding_service (name, provider, description, app_id) '
            "VALUES ('e', 'OpenAI', 'm', :a) RETURNING service_id"), {"a": app_id}).scalar_one()
        mem = conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, 'm', 'open', :e, 'p') RETURNING memory_id"), {"a": app_id, "e": emb}).scalar_one()
        agent = conn.execute(text(
            "INSERT INTO \"Agent\" (name, app_id, type) VALUES ('a', :a, 'agent') RETURNING agent_id"),
            {"a": app_id}).scalar_one()
        conn.execute(text(
            "INSERT INTO agent_memories (agent_id, memory_id, description) VALUES (:a, :m, 'd')"),
            {"a": agent, "m": mem})
    return app_id, emb


def test_agmem005_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    app_id, emb = _seed(ephemeral_db)
    _alembic_ok("upgrade", "agmem005")

    # AC-2: columns exist, existing rows keep read_write / NULL
    with ephemeral_db.connect() as conn:
        assert "default_access" in _columns(conn, "Memory")
        assert "access" in _columns(conn, "agent_memories")
        assert conn.execute(text('SELECT default_access FROM "Memory"')).scalars().all() == ["read_write"]
        assert conn.execute(text("SELECT access FROM agent_memories")).scalars().all() == [None]

    # AC-3: CHECK constraints reject invalid values, accept valid ones
    for stmt in (
        'UPDATE "Memory" SET default_access = \'none\'',
        'UPDATE "Memory" SET default_access = NULL',
        "UPDATE agent_memories SET access = 'rw'",
    ):
        with pytest.raises(sqlalchemy.exc.IntegrityError):
            with ephemeral_db.begin() as conn:
                conn.execute(text(stmt))
    for value in ("read", "write", "read_write"):
        with ephemeral_db.begin() as conn:
            conn.execute(text("UPDATE agent_memories SET access = :v"), {"v": value})
            conn.execute(text('UPDATE "Memory" SET default_access = :v'), {"v": value})
        with ephemeral_db.connect() as conn:
            assert conn.execute(text("SELECT access FROM agent_memories")).scalars().all() == [value]
            assert conn.execute(text('SELECT default_access FROM "Memory"')).scalars().all() == [value]
    with ephemeral_db.begin() as conn:
        conn.execute(text("UPDATE agent_memories SET access = NULL"))
        conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, 'm2', 'open', :e, 'p')"), {"a": app_id, "e": emb})
    with ephemeral_db.connect() as conn:
        assert conn.execute(text('SELECT default_access FROM "Memory" WHERE name = \'m2\'')
                            ).scalar_one() == "read_write"

    # AC-4: downgrade removes columns + checks, keeps the seeded rows
    with ephemeral_db.begin() as conn:
        conn.execute(text('DELETE FROM "Memory" WHERE name = \'m2\''))
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert "default_access" not in _columns(conn, "Memory")
        assert "access" not in _columns(conn, "agent_memories")
        assert "ck_memory_default_access" not in _check_names(conn, "Memory")
        assert "ck_agent_memory_access" not in _check_names(conn, "agent_memories")
        assert conn.execute(text('SELECT name FROM "Memory"')).scalars().all() == ["m"]
        assert conn.execute(text("SELECT description FROM agent_memories")).scalars().all() == ["d"]
    _alembic_ok("upgrade", "agmem005")
    with ephemeral_db.connect() as conn:
        assert conn.execute(text("SELECT access FROM agent_memories")).scalars().all() == [None]
