"""Round-trip test of the `agmem003` migration (pending turn processed_at).

Same ephemeral-database + real `alembic` CLI pattern as test_agmem001_migration.py.

Requires: the `db_test` docker-compose service on port 5433.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import psycopg2
import pytest
from sqlalchemy import create_engine, inspect, text

REPO_ROOT = Path(__file__).resolve().parents[2]

# Inside a test container the DB is not on localhost: override with TEST_DB_HOST.
DB_HOST = os.environ.get("TEST_DB_HOST", "localhost")
DB_PORT = "5433"
DB_SUPERUSER = "test_user"
DB_SUPERUSER_PASSWORD = "test_pass"  # pragma: allowlist secret
MAINTENANCE_DB = "test_db"
EPHEMERAL_DB_NAME = "mattin_test_agmem003_round_trip"
PARENT_REVISION = "agmem002"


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


def _seed_pending_turns(engine):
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
        conv = conn.execute(text(
            'INSERT INTO "Conversation" (agent_id, session_id, source, created_at, updated_at, message_count) '
            "VALUES (:a, 's1', 'PLAYGROUND', now(), now(), 0) RETURNING conversation_id"), {"a": agent}).scalar_one()
        for text_, processed in (("done", "now()"), ("pending", "NULL")):
            conn.execute(text(
                "INSERT INTO memory_pending_turn (conversation_id, memory_id, user_text, assistant_text, processed_at) "
                f"VALUES (:c, :m, :u, 'r', {processed})"), {"c": conv, "m": mem, "u": text_})


def test_agmem003_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _alembic_ok("upgrade", "agmem003")
    with ephemeral_db.connect() as conn:
        assert "processed_at" in _columns(conn, "memory_pending_turn")
    _seed_pending_turns(ephemeral_db)
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert "processed_at" not in _columns(conn, "memory_pending_turn")
        # the already-processed (context) row is gone, the pending one stays
        assert conn.execute(text("SELECT user_text FROM memory_pending_turn")).scalars().all() == ["pending"]
    _alembic_ok("upgrade", "agmem003")
