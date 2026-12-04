"""Round-trip test of the `agmem006` migration (memory buffer timers).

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
EPHEMERAL_DB_NAME = "mattin_test_agmem006_round_trip"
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


def _fails(engine, stmt):
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with engine.begin() as conn:
            conn.execute(text(stmt))


def _ok(engine, stmt):
    with engine.begin() as conn:
        conn.execute(text(stmt))


def _row(engine, table):
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(
            f"SELECT idle_flush_hours, context_retention_days FROM {table}")).all()]


def test_agmem006_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    app_id, emb = _seed(ephemeral_db)
    _alembic_ok("upgrade", "agmem006")

    # AC-1: columns exist, memory 1/7, link NULL/NULL
    with ephemeral_db.connect() as conn:
        for table in ("Memory", "agent_memories"):
            assert {"idle_flush_hours", "context_retention_days"} <= _columns(conn, table)
    assert _row(ephemeral_db, '"Memory"') == [(1, 7)]
    assert _row(ephemeral_db, "agent_memories") == [(None, None)]

    # AC-2: CHECKs reject out-of-range / NULL, accept the bounds
    for stmt in (
        'UPDATE "Memory" SET idle_flush_hours = -1',
        'UPDATE "Memory" SET idle_flush_hours = 49',
        'UPDATE "Memory" SET idle_flush_hours = NULL',
        'UPDATE "Memory" SET context_retention_days = 2',
        'UPDATE "Memory" SET context_retention_days = 366',
        'UPDATE "Memory" SET context_retention_days = NULL',
        "UPDATE agent_memories SET idle_flush_hours = -1",
        "UPDATE agent_memories SET idle_flush_hours = 49",
        "UPDATE agent_memories SET context_retention_days = 2",
        "UPDATE agent_memories SET context_retention_days = 366",
    ):
        _fails(ephemeral_db, stmt)
    for stmt in (
        'UPDATE "Memory" SET idle_flush_hours = 0, context_retention_days = 3',
        'UPDATE "Memory" SET idle_flush_hours = 48, context_retention_days = 365',
        "UPDATE agent_memories SET idle_flush_hours = 0, context_retention_days = 3",
        "UPDATE agent_memories SET idle_flush_hours = 48, context_retention_days = 365",
        "UPDATE agent_memories SET idle_flush_hours = NULL, context_retention_days = NULL",
        'UPDATE "Memory" SET idle_flush_hours = 1, context_retention_days = 7',
    ):
        _ok(ephemeral_db, stmt)
    assert _row(ephemeral_db, '"Memory"') == [(1, 7)]
    assert _row(ephemeral_db, "agent_memories") == [(None, None)]

    # A new Memory without the columns gets the defaults
    with ephemeral_db.begin() as conn:
        conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, 'm2', 'open', :e, 'p')"), {"a": app_id, "e": emb})
    assert _row(ephemeral_db, "\"Memory\" WHERE name = 'm2'") == [(1, 7)]
    _ok(ephemeral_db, "DELETE FROM \"Memory\" WHERE name = 'm2'")

    # AC-3: downgrade removes columns + checks, keeps the seeded rows
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        for table, checks in (
            ("Memory", ("ck_memory_idle_flush_hours", "ck_memory_context_retention_days")),
            ("agent_memories", ("ck_agent_memory_idle_flush_hours",
                                "ck_agent_memory_context_retention_days")),
        ):
            assert not {"idle_flush_hours", "context_retention_days"} & _columns(conn, table)
            assert not set(checks) & _check_names(conn, table)
        assert conn.execute(text('SELECT name FROM "Memory"')).scalars().all() == ["m"]
        assert conn.execute(text("SELECT description FROM agent_memories")).scalars().all() == ["d"]
    _alembic_ok("upgrade", "agmem006")
    assert _row(ephemeral_db, '"Memory"') == [(1, 7)]
    assert _row(ephemeral_db, "agent_memories") == [(None, None)]
