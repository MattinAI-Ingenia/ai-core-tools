"""Round-trip test of the `agmem008` migration (Memory.max_facts and cap_strategy).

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
EPHEMERAL_DB_NAME = "mattin_test_agmem008_round_trip"
PARENT_REVISION = "agmem007"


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




def _caps(engine):
    with engine.connect() as conn:
        return conn.execute(text('SELECT name, max_facts, cap_strategy FROM "Memory" ORDER BY name')).all()


def _stmt(engine, sql, value, fails):
    if fails:
        with pytest.raises(sqlalchemy.exc.IntegrityError):
            with engine.begin() as conn:
                conn.execute(text(sql), {"v": value})
    else:
        with engine.begin() as conn:
            conn.execute(text(sql), {"v": value})


def test_agmem008_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    with ephemeral_db.begin() as conn:
        app_id = conn.execute(text(
            "INSERT INTO \"App\" (name, slug) VALUES ('mem app', 'mem-app') RETURNING app_id")).scalar_one()
        emb = conn.execute(text(
            'INSERT INTO embedding_service (name, provider, description, app_id) '
            "VALUES ('e', 'OpenAI', 'm', :a) RETURNING service_id"), {"a": app_id}).scalar_one()
    _add_memory(ephemeral_db, app_id, emb, "m")
    _alembic_ok("upgrade", "agmem008")

    # AC-1: existing and new memories: no cap, strategy 'oldest'
    _add_memory(ephemeral_db, app_id, emb, "m2")
    assert _caps(ephemeral_db) == [("m", None, "oldest"), ("m2", None, "oldest")]

    # AC-2: CHECK constraints
    upd_f = 'UPDATE "Memory" SET max_facts = :v'
    upd_s = 'UPDATE "Memory" SET cap_strategy = :v'
    for v in (9, 1001):
        _stmt(ephemeral_db, upd_f, v, True)
    for v in ("merge_oldest", "llm_forget", "lru", None):
        _stmt(ephemeral_db, upd_s, v, True)
    for v in (10, 1000, None):
        _stmt(ephemeral_db, upd_f, v, False)
    for v in ("least_useful", "least_recalled", "oldest"):
        _stmt(ephemeral_db, upd_s, v, False)
    assert _caps(ephemeral_db) == [("m", None, "oldest"), ("m2", None, "oldest")]

    # AC-3: downgrade drops columns and checks, keeps memories; upgrade again works
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        cols = _columns(conn, "Memory")
        assert "max_facts" not in cols and "cap_strategy" not in cols
        checks = _check_names(conn, "Memory")
        assert "ck_memory_max_facts" not in checks and "ck_memory_cap_strategy" not in checks
        assert conn.execute(text('SELECT name FROM "Memory" ORDER BY name')).scalars().all() == ["m", "m2"]
    _alembic_ok("upgrade", "agmem008")
    assert _caps(ephemeral_db) == [("m", None, "oldest"), ("m2", None, "oldest")]
