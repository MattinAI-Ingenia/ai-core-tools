"""Unit tests for MemorySiloService (no DB, no vector store)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from services.memory_silo_service import MemorySiloService, PurgeResult, SiloKey, hash_external_id

SVC = "services.memory_silo_service"
H = hash_external_id("abc")


def mem(scope):
    return SimpleNamespace(memory_id=1, app_id=7, scope=scope, description=None,
                           embedding_service_id=3, vector_db_type="PGVECTOR")


@pytest.mark.parametrize("scope,uid,ext,expected", [
    ("user", 5, None, ("u", 5, None)),
    ("user", 5, H, ("e", None, H)),              # external-id hash wins
    ("open", 5, H, ("e", None, H)),              # ... regardless of scope
    ("open", 5, None, ("o", None, None)),
    ("open", None, None, ("o", None, None)),
    ("user", None, None, None),                  # user scope needs a user
    ("user", True, None, None),                  # bool is not a user id
    ("user", "5", None, None),
])
def test_resolve_silo_key(scope, uid, ext, expected):
    key = MemorySiloService.resolve_silo_key(mem(scope), uid, ext)
    assert (tuple(key) if key else None) == expected


@pytest.mark.parametrize("bad", ["a" * 256, "sec\x00ret", "sec​ret", "sec\nret", "sec ret", "sec\ud800ret",
                                 None, 5])
def test_hash_rejects(bad):
    with pytest.raises(ValueError) as exc:
        hash_external_id(bad)
    assert not isinstance(bad, str) or bad[:3] not in str(exc.value)


def test_hash_is_nfc_normalised():
    assert hash_external_id("é") == hash_external_id("é")


@pytest.mark.parametrize("bad", ["abcdef", "A" * 64, "g" * 64, "a" * 63, "a" * 65, "555555"])
def test_resolve_rejects_non_hash_external_id(bad):
    with pytest.raises(ValueError) as exc:
        MemorySiloService.resolve_silo_key(mem("open"), None, bad)
    assert bad not in str(exc.value)


@pytest.mark.parametrize("empty", ["", "   ", "\t"])
def test_hash_empty_is_absent(empty):
    assert hash_external_id(empty) is None


def test_hash_accepts_strips_and_is_sha256():
    assert hash_external_id("  ok-1 ") == hash_external_id("ok-1")
    assert len(hash_external_id("a" * 255)) == 64
    assert hash_external_id("é ü/ñ") is not None  # no charset restriction


def test_numeric_external_id_never_collides_with_user_or_open_key():
    """AC-11: external id "5" is neither user 5's key nor the open (common) key."""
    ext = MemorySiloService.resolve_silo_key(mem("user"), 5, hash_external_id("5"))
    assert ext != MemorySiloService.resolve_silo_key(mem("user"), 5)
    assert ext != MemorySiloService.resolve_silo_key(mem("open"))
    assert ext.user_id is None and ext.external_id != "5"


def test_get_or_create_existing_skips_insert():
    existing = object()
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.get_silo.return_value = existing
        assert MemorySiloService.get_or_create_silo(MagicMock(), mem("open"), SiloKey('o', None, None)) is existing
        repo.insert_silo_if_absent.assert_not_called()
        # lookup is always filtered by memory_id AND app_id
        assert repo.get_silo.call_args.args[1:3] == (1, 7)


def test_get_silo_for_key_is_read_only():
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.get_silo.return_value = None
        assert MemorySiloService.get_silo_for_key(MagicMock(), 1, 7, SiloKey('u', 9, None)) is None
        repo.insert_silo_if_absent.assert_not_called()


def test_get_or_create_insert_uses_memory_app_id():
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.get_silo.side_effect = [None, "created"]
        caller_db = MagicMock()
        with patch(f"{SVC}.SessionLocal") as sl:
            res = MemorySiloService.get_or_create_silo(caller_db, mem("user"), SiloKey('u', 9, None))
        assert res == "created"
        caller_db.commit.assert_not_called()  # caller's session never committed
        assert repo.insert_silo_if_absent.call_args.args[0] is sl.return_value
        vals = repo.insert_silo_if_absent.call_args.args[1]
        assert vals["app_id"] == 7 and vals["memory_id"] == 1 and vals["user_id"] == 9
        assert vals["silo_type"] == "MEMORY" and vals["name"] == "memory_1_u_9"


def test_external_silo_name_uses_hash_prefix_only():
    with patch(f"{SVC}.MemoryRepository") as repo, patch(f"{SVC}.SessionLocal"):
        repo.get_silo.side_effect = [None, "created"]
        MemorySiloService.get_or_create_silo(MagicMock(), mem("open"), SiloKey('e', None, H))
        vals = repo.insert_silo_if_absent.call_args.args[1]
        assert vals["name"] == f"memory_1_e_{H[:16]}" and vals["external_id"] == H


def silo(i):
    return SimpleNamespace(silo_id=i, memory_id=1, vector_db_type="PGVECTOR", embedding_service=None)


def test_purge_isolates_failures_and_keeps_failed_row():
    silos = [silo(i) for i in (1, 2, 3)]
    db = MagicMock()
    deleted = []

    def drop(_db, snap):
        if snap.silo_id == 2:
            raise RuntimeError("backend down")

    with patch.object(MemorySiloService, "_drop_collection", side_effect=drop), \
            patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        repo.delete_silo_row.side_effect = lambda d, sid: deleted.append(sid)
        res = MemorySiloService.purge_silos(db, silos)

    assert isinstance(res, PurgeResult)
    assert res.failed_ids == [2] and res.purged_ids == [1, 3] and not res.complete
    assert deleted == [1, 3]  # row of the failed silo is NOT deleted
    assert [c.args[1] for c in repo.lock_silo.call_args_list] == [1, 2, 3]  # advisory lock per silo


def test_purge_rechecks_row_and_skips_vanished_silo():
    with patch.object(MemorySiloService, "_drop_collection") as drop, patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = False
        res = MemorySiloService.purge_silos(MagicMock(), [silo(1)])
    drop.assert_not_called()
    assert res.complete and res.purged_ids == [1]


class _Qdrant404(Exception):
    status_code = 404


def test_pgvector_drop_uses_sql_not_a_store():
    with patch(f"{SVC}._get_vector_store") as gvs, patch(f"{SVC}._invalidate_cache") as inv, \
            patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        for _ in range(2):
            res = MemorySiloService.purge_silos(MagicMock(), [silo(5)])
            assert res.complete
    gvs.assert_not_called()  # no embeddings client / PGVector object is ever built
    assert repo.drop_pgvector_collection.call_count == 2 and inv.call_count == 2


@pytest.mark.parametrize("exc", [None, _Qdrant404()])
def test_qdrant_drop_deletes_the_tenant_and_missing_collection_is_success(exc):
    store = MagicMock()
    store.delete_tenant.side_effect = exc
    snap_silo = SimpleNamespace(silo_id=5, memory_id=9, vector_db_type="QDRANT", embedding_service=None)
    with patch(f"{SVC}._get_vector_store", return_value=store), patch(f"{SVC}._invalidate_cache"), \
            patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        res = MemorySiloService.purge_silos(MagicMock(), [snap_silo])
    assert res.complete and not res.failed_ids
    store.collection_exists.assert_not_called()
    store.delete_tenant.assert_called_once_with("memory_9", "5")  # the memory's shared collection: never dropped
    store.delete_collection.assert_not_called()


def test_qdrant_outage_fails_closed_and_keeps_row():
    store = MagicMock()
    store.delete_tenant.side_effect = ConnectionError('down')
    qsilo = SimpleNamespace(silo_id=3, memory_id=1, vector_db_type='QDRANT', embedding_service=None)
    with patch(f'{SVC}._get_vector_store', return_value=store), patch(f'{SVC}.MemoryRepository') as repo:
        repo.silo_exists.return_value = True
        res = MemorySiloService.purge_silos(MagicMock(), [qsilo])
    assert res.failed_ids == [3] and not res.complete
    repo.delete_silo_row.assert_not_called()


def test_over_budget_after_vector_call_keeps_row():
    clock = iter([0.0, 0.0, 100.0, 100.0, 100.0, 100.0])  # deadline, remaining check, then over budget
    with patch.object(MemorySiloService, '_drop_collection'), patch(f'{SVC}.MemoryRepository') as repo, \
            patch(f'{SVC}.time.monotonic', side_effect=lambda: next(clock)):
        repo.silo_exists.return_value = True
        res = MemorySiloService.purge_silos(MagicMock(), [silo(1)])
    assert res.failed_ids == [1]
    repo.delete_silo_row.assert_not_called()


def test_non_404_errors_fail_the_silo():
    store = MagicMock()
    err = RuntimeError("boom")
    err.status_code = 500
    store.delete_tenant.side_effect = err
    qsilo = SimpleNamespace(silo_id=1, memory_id=1, vector_db_type="QDRANT", embedding_service=None)
    with patch(f"{SVC}._get_vector_store", return_value=store), patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        res = MemorySiloService.purge_silos(MagicMock(), [qsilo])
    assert res.failed_ids == [1]
    repo.delete_silo_row.assert_not_called()


def test_lock_timeout_lands_in_failed_ids_and_keeps_row():
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.lock_silo.side_effect = RuntimeError("lock timeout")
        res = MemorySiloService.purge_silos(MagicMock(), [silo(1)])
    assert res.failed_ids == [1]
    repo.delete_silo_row.assert_not_called()
    # lock wait is bounded by the budget (<= 5s) and a statement timeout is passed too
    lock_ms, stmt_ms = repo.lock_silo.call_args.args[2:]
    assert 1 <= lock_ms <= 5000 and 1 <= stmt_ms <= 15000


def test_relist_catches_silo_created_after_first_snapshot():
    calls = []
    with patch.object(MemorySiloService, "_drop_collection"), patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        repo.delete_silo_row.side_effect = lambda d, sid: calls.append(sid)
        res = MemorySiloService.purge_silos(
            MagicMock(), [silo(1)], relist=lambda db: [silo(1), silo(2)])
    assert res.complete and calls == [1, 2]


def test_delete_user_silos_passes_app_id_to_repo():
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.list_silos_for_user.return_value = []
        MemorySiloService.delete_user_silos(MagicMock(), 9, app_id=7)
        MemorySiloService.delete_user_silos(MagicMock(), 9)
    assert [c.args[1:] for c in repo.list_silos_for_user.call_args_list] == [(9, 7), (9, None)]


def test_reset_and_delete_memory_scope_by_app():
    m = mem("open")
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.list_silos_for_memory.return_value = []
        MemorySiloService.reset_memory(MagicMock(), m)
        MemorySiloService.delete_memory_silos(MagicMock(), m)
        assert all(c.args[1:] == (1, 7) for c in repo.list_silos_for_memory.call_args_list)


def qmem():
    return SimpleNamespace(memory_id=4, app_id=7, vector_db_type="QDRANT")


@pytest.mark.parametrize("exc,complete", [(None, True), (_Qdrant404(), True), (ConnectionError("down"), False)])
def test_delete_memory_silos_drops_the_shared_qdrant_collection(exc, complete):
    store = MagicMock()
    store.delete_collection.side_effect = exc
    with patch(f"{SVC}._get_vector_store", return_value=store), patch(f"{SVC}.MemoryRepository") as repo:
        repo.list_silos_for_memory.return_value = []
        res = MemorySiloService.delete_memory_silos(MagicMock(), qmem())
    store.delete_collection.assert_called_once_with("memory_4")
    assert res.complete is complete and res.failed_ids == []  # a failed drop is retryable, never silent


def test_delete_memory_silos_keeps_the_collection_when_a_silo_failed_and_on_reset():
    store = MagicMock()
    with patch(f"{SVC}._get_vector_store", return_value=store), patch(f"{SVC}.MemoryRepository") as repo, \
            patch.object(MemorySiloService, "purge_silos", return_value=PurgeResult(failed_ids=[3])):
        repo.list_silos_for_memory.return_value = []
        assert not MemorySiloService.delete_memory_silos(MagicMock(), qmem()).complete
    with patch(f"{SVC}._get_vector_store", return_value=store), patch(f"{SVC}.MemoryRepository") as repo:
        repo.list_silos_for_memory.return_value = []
        MemorySiloService.reset_memory(MagicMock(), qmem())
    store.delete_collection.assert_not_called()


def test_delete_memory_silos_pgvector_drops_no_shared_collection():
    with patch(f"{SVC}._get_vector_store") as gvs, patch(f"{SVC}.MemoryRepository") as repo:
        repo.list_silos_for_memory.return_value = []
        assert MemorySiloService.delete_memory_silos(MagicMock(), mem("open")).complete
    gvs.assert_not_called()


def test_snapshot_failure_returns_all_failed_instead_of_raising():
    silos = [silo(1), silo(2)]
    with patch.object(MemorySiloService, "_snapshot", side_effect=RuntimeError("x")):
        res = MemorySiloService.purge_silos(MagicMock(), silos)
    assert res.failed_ids == [1, 2] and not res.complete


def test_budget_exhausted_moves_remaining_silos_to_failed():
    with patch(f"{SVC}.PURGE_TIME_BUDGET_S", 0), patch.object(MemorySiloService, "_drop_collection") as drop, \
            patch(f"{SVC}.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        res = MemorySiloService.purge_silos(MagicMock(), [silo(1), silo(2)])
    drop.assert_not_called()
    assert res.failed_ids == [1, 2] and not res.complete


def test_add_recalls_pgvector_dispatch():
    db = MagicMock()
    with patch(f"{SVC}.set_local_timeouts") as lt, \
            patch(f"{SVC}.MemoryRepository.add_pgvector_recalls", return_value=2) as repo:
        assert MemorySiloService.add_recalls(db, 1, 9, "PGVECTOR", ("b", "a", "b")) == 2
    lt.assert_called_once_with(db, 250, 5000)
    repo.assert_called_once_with(db, 9, ["a", "b"])
    db.commit.assert_called_once()
    with patch(f"{SVC}.set_local_timeouts"), \
            patch(f"{SVC}.MemoryRepository.add_pgvector_recalls", side_effect=RuntimeError("x")):
        with pytest.raises(RuntimeError):
            MemorySiloService.add_recalls(db, 1, 9, "PGVECTOR", ["a"])
    db.rollback.assert_called_once()


def test_add_recalls_qdrant_dispatch_does_not_touch_db():
    db = MagicMock()
    with patch(f"{SVC}._get_vector_store") as gvs:
        gvs.return_value.add_recalls.return_value = 1
        assert MemorySiloService.add_recalls(db, 1, 9, "QDRANT", ["a"]) == 1
    gvs.return_value.add_recalls.assert_called_once_with("memory_1", ["a"], "9")
    assert db.method_calls == []
