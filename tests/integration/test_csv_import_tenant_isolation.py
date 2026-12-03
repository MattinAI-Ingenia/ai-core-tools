"""Cross-tenant isolation for the CSV import endpoints.

A job (or row) id must only be reachable through the repository that owns it.
Mirrors the real-commit pattern of test_csv_import_retry.py: the router's
guard queries must see the foreign job through a real commit, not savepoints.
"""
import io

import pytest
from fastapi.testclient import TestClient

from db.database import SessionLocal, get_db
from models.import_job_row import ImportJobRow
from models.enums.import_job_status import ImportJobStatus
from models.repository import Repository
from services.import_job_service import ImportJobService
from tests.integration.csv_import_helpers import setup_repository_and_app, cleanup_app
from utils.local_auth_tokens import mint_access_token


@pytest.fixture
def tenant_setup(test_engine, monkeypatch):
    """Caller's repository + a foreign job belonging to another repository of the same app."""
    from main import app

    import services.system_skills_seeder as _seeder
    monkeypatch.setattr(_seeder, "seed_system_skills", lambda _db: None)

    db = SessionLocal()
    try:
        repository, app_id = setup_repository_and_app(db)
        # A second repository in the same app owns the foreign job the tests target.
        other_repo = Repository(name="CSV Import Other Repo", type="REPO", status="active",
                                app_id=app_id, silo_id=repository.silo_id)
        db.add(other_repo)
        db.flush()

        foreign_job = ImportJobService.create_job(
            other_repo.repository_id,
            io.BytesIO(b"link\nhttp://a.com/x.pdf\n"),
            'link', db,
        )
        foreign_row_id = foreign_job.rows[0].id
        # Close the foreign job so a second job can be created in the caller's repo.
        foreign_job.status = ImportJobStatus.REVIEW
        db.flush()

        own_job = ImportJobService.create_job(
            repository.repository_id,
            io.BytesIO(b"link\nhttp://a.com/own.pdf\n"),
            'link', db,
        )
        own_row_id = own_job.rows[0].id
        db.commit()
    except Exception:
        db.close()
        raise

    from models.user import User
    user = db.query(User).filter(User.email.like('csv-import-test-%')).order_by(User.user_id.desc()).first()
    token, _ = mint_access_token(user.user_id, user.email, user.name)
    # Release the open transaction before app startup: its CREATE INDEX CONCURRENTLY
    # waits for every open transaction and would deadlock against this session.
    db.refresh(repository)
    foreign_job_id, own_job_id = foreign_job.id, own_job.id
    db.close()
    headers = {"Authorization": f"Bearer {token}"}

    def override_get_db():
        session = SessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=True) as client:
        yield (client, repository, app_id, foreign_job_id, foreign_row_id, own_job_id, own_row_id, headers)
    app.dependency_overrides.pop(get_db, None)

    cleanup_app(app_id)


def _base(repository, app_id):
    return f"/internal/apps/{app_id}/repositories/{repository.repository_id}"


def _row_status(row_id):
    db = SessionLocal()
    try:
        return db.query(ImportJobRow).filter(ImportJobRow.id == row_id).first().status
    finally:
        db.close()


def test_get_foreign_job_is_404(tenant_setup):
    client, repository, app_id, foreign_job_id, foreign_row_id, _, _, headers = tenant_setup
    resp = client.get(f"{_base(repository, app_id)}/csv-imports/{foreign_job_id}", headers=headers)
    assert resp.status_code == 404


def test_confirm_foreign_job_is_404_and_leaves_rows_untouched(tenant_setup):
    client, repository, app_id, foreign_job_id, foreign_row_id, _, _, headers = tenant_setup
    resp = client.post(f"{_base(repository, app_id)}/csv-imports/{foreign_job_id}/confirm",
                       headers=headers, json={"row_ids": [foreign_row_id]})
    assert resp.status_code == 404
    # The background downloader may already have failed the fake URL; what matters is no confirm/discard.
    assert _row_status(foreign_row_id).value not in ("CONFIRMED", "DISCARDED")


def test_discard_foreign_job_is_404(tenant_setup):
    client, repository, app_id, foreign_job_id, foreign_row_id, _, _, headers = tenant_setup
    resp = client.post(f"{_base(repository, app_id)}/csv-imports/{foreign_job_id}/discard",
                       headers=headers, json={"row_ids": [foreign_row_id]})
    assert resp.status_code == 404


def test_estimate_foreign_job_is_404(tenant_setup):
    client, repository, app_id, foreign_job_id, foreign_row_id, _, _, headers = tenant_setup
    resp = client.post(f"{_base(repository, app_id)}/csv-imports/{foreign_job_id}/estimate",
                       headers=headers, json={"row_ids": [foreign_row_id]})
    assert resp.status_code == 404


def test_retry_foreign_job_is_404(tenant_setup):
    client, repository, app_id, foreign_job_id, foreign_row_id, _, _, headers = tenant_setup
    resp = client.post(f"{_base(repository, app_id)}/csv-imports/{foreign_job_id}/rows/{foreign_row_id}/retry",
                       headers=headers)
    assert resp.status_code == 404


def test_retry_row_of_a_foreign_job_is_404(tenant_setup):
    # Own job, foreign row: the row must belong to the job being retried.
    client, repository, app_id, _, foreign_row_id, own_job_id, _, headers = tenant_setup
    resp = client.post(f"{_base(repository, app_id)}/csv-imports/{own_job_id}/rows/{foreign_row_id}/retry",
                       headers=headers)
    assert resp.status_code == 404
