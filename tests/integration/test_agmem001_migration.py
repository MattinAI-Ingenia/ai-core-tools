"""Round-trip test of the real `agmem001` migration (shared agent memory).

Same ephemeral-database + real `alembic` CLI pattern as test_ichat004_migration.py.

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
EPHEMERAL_DB_NAME = "mattin_test_agmem001_round_trip"
PARENT_REVISION = "ichat004"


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


def _tables(conn):
    return set(inspect(conn).get_table_names())


def _columns(conn, table):
    return {c["name"] for c in inspect(conn).get_columns(table)}


def _count(conn, sql, **params):
    return conn.execute(text(sql), params).scalar_one()


def test_agmem001_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    _alembic_ok("upgrade", "agmem001")
    with ephemeral_db.connect() as conn:
        assert {"Memory", "agent_memories", "memory_pending_turn"} <= _tables(conn)
        assert {"memory_id", "user_id", "external_id"} <= _columns(conn, "Silo")
        assert "memory_enabled" in _columns(conn, "Agent")
        assert "memory_excluded" in _columns(conn, "Conversation")
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert not {"Memory", "agent_memories", "memory_pending_turn"} & _tables(conn)
        assert not {"memory_id", "user_id", "external_id"} & _columns(conn, "Silo")
        assert "memory_enabled" not in _columns(conn, "Agent")
        assert "memory_excluded" not in _columns(conn, "Conversation")
    _alembic_ok("upgrade", "agmem001")


def _seed_memory_silo(engine, vdb="PGVECTOR"):
    with engine.begin() as conn:
        app_id = conn.execute(text(
            'INSERT INTO "App" (name, slug) VALUES (\'mem app\', \'mem-app\') RETURNING app_id')).scalar_one()
        emb = conn.execute(text(
            'INSERT INTO embedding_service (name, provider, description, app_id) '
            "VALUES ('e', 'OpenAI', 'm', :a) RETURNING service_id"), {"a": app_id}).scalar_one()
        mem = conn.execute(text(
            'INSERT INTO "Memory" (app_id, name, scope, embedding_service_id, extraction_prompt) '
            "VALUES (:a, 'm', 'open', :e, 'p') RETURNING memory_id"), {"a": app_id, "e": emb}).scalar_one()
        silo = conn.execute(text(
            'INSERT INTO "Silo" (name, app_id, silo_type, vector_db_type, memory_id, is_frozen) '
            "VALUES ('s', :a, 'MEMORY', :v, :m, false) RETURNING silo_id"),
            {"a": app_id, "v": vdb, "m": mem}).scalar_one()
        agent = conn.execute(text(
            "INSERT INTO \"Agent\" (name, app_id, type) VALUES ('a', :a, 'agent') RETURNING agent_id"), {"a": app_id}).scalar_one()
        conn.execute(text("INSERT INTO agent_memories (agent_id, memory_id, description) VALUES (:g, :m, 'd')"),
                     {"g": agent, "m": mem})
        conv = conn.execute(text(
            'INSERT INTO "Conversation" (agent_id, session_id, source, created_at, updated_at, message_count) '
            "VALUES (:a, 's1', 'PLAYGROUND', now(), now(), 0) RETURNING conversation_id"), {"a": agent}).scalar_one()
        conn.execute(text("INSERT INTO memory_pending_turn (conversation_id, memory_id, user_text) VALUES (:c, :m, 'u')"),
                     {"c": conv, "m": mem})
        conn.execute(text("CREATE TABLE IF NOT EXISTS langchain_pg_collection (uuid uuid PRIMARY KEY, name text)"))
        conn.execute(text("CREATE TABLE IF NOT EXISTS langchain_pg_embedding (id serial PRIMARY KEY, collection_id uuid)"))
        conn.execute(text("INSERT INTO langchain_pg_collection VALUES (gen_random_uuid(), :n)"),
                     {"n": f"silo_{silo}"})
        conn.execute(text("INSERT INTO langchain_pg_collection VALUES (gen_random_uuid(), 'silo_other')"))
        conn.execute(text("INSERT INTO langchain_pg_embedding (collection_id) SELECT uuid FROM langchain_pg_collection"))
    return silo


def test_downgrade_purges_pgvector_collections_of_memory_silos(ephemeral_db):
    _alembic_ok("upgrade", "agmem001")
    silo = _seed_memory_silo(ephemeral_db)
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert _count(conn, 'SELECT count(*) FROM "Silo" WHERE silo_id = :s', s=silo) == 0
        assert _count(conn, "SELECT count(*) FROM langchain_pg_collection WHERE name = :n", n=f"silo_{silo}") == 0
        # unrelated collection and its embedding survive
        assert _count(conn, "SELECT count(*) FROM langchain_pg_collection WHERE name = 'silo_other'") == 1
        assert _count(conn, "SELECT count(*) FROM langchain_pg_embedding") == 1
    _alembic_ok("upgrade", "agmem001")


def test_downgrade_refuses_when_a_memory_silo_lives_in_qdrant(ephemeral_db):
    _alembic_ok("upgrade", "agmem001")
    silo = _seed_memory_silo(ephemeral_db, vdb="QDRANT")
    result = _run_alembic("downgrade", PARENT_REVISION)
    assert result.returncode != 0
    assert "Qdrant" in result.stderr + result.stdout
    with ephemeral_db.connect() as conn:  # schema and data intact
        assert "Memory" in _tables(conn)
        assert "memory_excluded" in _columns(conn, "Conversation")
        assert _count(conn, 'SELECT count(*) FROM "Silo" WHERE silo_id = :s', s=silo) == 1
        assert _count(conn, "SELECT count(*) FROM langchain_pg_collection WHERE name = :n", n=f"silo_{silo}") == 1


def test_legacy_memory_silo_type_is_rewritten_and_constraints_and_indexes_round_trip(ephemeral_db):
    _alembic_ok("upgrade", PARENT_REVISION)
    with ephemeral_db.begin() as conn:
        app_id = conn.execute(text(
            'INSERT INTO "App" (name, slug) VALUES (\'legacy\', \'legacy\') RETURNING app_id')).scalar_one()
        silo = conn.execute(text(
            'INSERT INTO "Silo" (name, app_id, silo_type, is_frozen) VALUES (\'l\', :a, \'MEMORY\', false) '
            "RETURNING silo_id"), {"a": app_id}).scalar_one()
    _alembic_ok("upgrade", "agmem001")
    silo_idx = {"uq_silo_memory_user", "uq_silo_memory_external", "uq_silo_memory_open",
                "ix_silo_user_id", "ix_silo_memory_id"}
    checks = {"ck_silo_memory_user_not_both_external", "ck_silo_memory_type_consistency",
              "ck_silo_memory_keys_require_memory"}
    with ephemeral_db.connect() as conn:
        assert _count(conn, 'SELECT silo_type FROM "Silo" WHERE silo_id = :s', s=silo) == "CUSTOM"
        assert silo_idx <= {i["name"] for i in inspect(conn).get_indexes("Silo")}
        assert checks <= {c["name"] for c in inspect(conn).get_check_constraints("Silo")}
    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.connect() as conn:
        assert not silo_idx & {i["name"] for i in inspect(conn).get_indexes("Silo")}
        assert not checks & {c["name"] for c in inspect(conn).get_check_constraints("Silo")}
