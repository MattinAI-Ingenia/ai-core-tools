"""Round-trip test of the real `silohealth001` migration (Silo health + rebuild state).

Same ephemeral-database + real `alembic` CLI pattern as
`tests/integration/test_ichat001_migration.py`.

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

DB_HOST = "localhost"
DB_PORT = "5433"
DB_SUPERUSER = "test_user"
DB_SUPERUSER_PASSWORD = "test_pass"  # pragma: allowlist secret
MAINTENANCE_DB = "test_db"
EPHEMERAL_DB_NAME = "mattin_test_silohealth001_round_trip"
PARENT_REVISION = "merge007"

NEW_COLUMNS = {"last_error", "last_error_at", "rebuild_state", "rebuild_progress"}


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


def _silo_columns(conn) -> set[str]:
    return {c["name"] for c in inspect(conn).get_columns("Silo")}


def test_silohealth001_upgrade_downgrade_upgrade(ephemeral_db):
    # Start at the parent revision: the new columns must be absent.
    _alembic_ok("upgrade", PARENT_REVISION)
    with ephemeral_db.begin() as conn:
        assert NEW_COLUMNS.isdisjoint(_silo_columns(conn))
        silo_id = conn.execute(
            text('INSERT INTO "Silo" (name, vector_db_type) VALUES (:n, :t) RETURNING silo_id'),
            {"n": "pre-migration", "t": "LIGHTRAG"},
        ).scalar_one()

    _alembic_ok("upgrade", "silohealth001")
    with ephemeral_db.begin() as conn:
        assert NEW_COLUMNS.issubset(_silo_columns(conn))
        # The pre-existing silo survives with all columns NULL.
        row = conn.execute(
            text("SELECT last_error, last_error_at, rebuild_state, rebuild_progress "
                 'FROM "Silo" WHERE silo_id = :sid'),
            {"sid": silo_id},
        ).fetchone()
        assert row == (None, None, None, None)

    _alembic_ok("downgrade", PARENT_REVISION)
    with ephemeral_db.begin() as conn:
        assert NEW_COLUMNS.isdisjoint(_silo_columns(conn))
        # The silo row survives the downgrade.
        count = conn.execute(
            text('SELECT count(*) FROM "Silo" WHERE silo_id = :sid'), {"sid": silo_id}
        ).scalar_one()
        assert count == 1

    # Re-upgrade is clean (idempotence of the migration chain).
    _alembic_ok("upgrade", "silohealth001")
