"""Round-trip test of the `agmem002` migration (per-agent memory overrides).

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
EPHEMERAL_DB_NAME = "mattin_test_agmem002_round_trip"
PARENT_REVISION = "agmem001"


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


def _checks(conn, table):
    return {c["name"] for c in inspect(conn).get_check_constraints(table)}


def _insert_link(engine, recall_k=None, write_every=None):
    """Seed one agent link with (optional) overrides and a second plain (inherit) link on the same memory.

    Returns ``(agent_id, inherit_agent_id, memory_id)``.
    """
    with engine.begin() as conn:
        app_id = conn.execute(text(
            'INSERT INTO "App" (name, slug) VALUES (\'ovr app\', \'ovr-app\') RETURNING app_id')).scalar_one()
        emb = conn.execute(text(
            'INSERT INTO embedding_service (name, provider, description, app_id) '
            "VALUES ('e', 'OpenAI', 'm', :a) RETURNING service_id"), {"a": app_id}).scalar_one()
        mem = conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, 'm', 'open', :e, 'p') RETURNING memory_id"), {"a": app_id, "e": emb}).scalar_one()
        agents = []
        for name in ("a", "b"):
            agents.append(conn.execute(text(
                "INSERT INTO \"Agent\" (name, app_id, type) VALUES (:n, :a, 'agent') RETURNING agent_id"),
                {"n": name, "a": app_id}).scalar_one())
        agent, inherit_agent = agents
        conn.execute(text(
            "INSERT INTO agent_memories (agent_id, memory_id, description, recall_k, write_every_n_turns) "
            "VALUES (:g, :m, 'd', :k, :w)"), {"g": agent, "m": mem, "k": recall_k, "w": write_every})
        conn.execute(text("INSERT INTO agent_memories (agent_id, memory_id, description) VALUES (:g, :m, 'd')"),
                     {"g": inherit_agent, "m": mem})
    return agent, inherit_agent, mem


def test_agmem002_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _alembic_ok("upgrade", "agmem002")
    with ephemeral_db.connect() as conn:
        assert {"recall_k", "write_every_n_turns"} <= _columns(conn, "agent_memories")
        assert {"ck_agent_memory_recall_k", "ck_agent_memory_write_every_n_turns"} <= _checks(conn, "agent_memories")
    agent, inherit_agent, mem = _insert_link(ephemeral_db, recall_k=9, write_every=2)
    with ephemeral_db.connect() as conn:
        row = conn.execute(text(
            "SELECT recall_k, write_every_n_turns FROM agent_memories "
            "WHERE agent_id = :g AND memory_id = :m"), {"g": agent, "m": mem}).fetchone()
        assert row == (9, 2)
        # NULL = inherit is accepted
        row = conn.execute(text(
            "SELECT recall_k, write_every_n_turns FROM agent_memories "
            "WHERE agent_id = :g AND memory_id = :m"), {"g": inherit_agent, "m": mem}).fetchone()
        assert row == (None, None)
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert not {"recall_k", "write_every_n_turns"} & _columns(conn, "agent_memories")
        assert not {"ck_agent_memory_recall_k", "ck_agent_memory_write_every_n_turns"} & _checks(conn, "agent_memories")
    _alembic_ok("upgrade", "agmem002")


def test_out_of_range_overrides_are_refused(ephemeral_db):
    _alembic_ok("upgrade", "agmem002")
    agent, _inherit, mem = _insert_link(ephemeral_db, recall_k=9, write_every=2)
    with ephemeral_db.begin() as conn:
        with pytest.raises(Exception):
            conn.execute(text(
                "UPDATE agent_memories SET recall_k = 21 WHERE agent_id = :g AND memory_id = :m"),
                {"g": agent, "m": mem})
        with pytest.raises(Exception):
            conn.execute(text(
                "UPDATE agent_memories SET write_every_n_turns = 0 WHERE agent_id = :g AND memory_id = :m"),
                {"g": agent, "m": mem})
