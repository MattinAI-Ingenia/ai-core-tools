"""DT-8: only ADMINISTRATOR+ may enable or lower a memory's fact cap (pure rule + service guards)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from schemas.memory_schemas import MemoryCreateSchema, MemoryUpdateSchema
from services.memory_service import MemoryService, _cap_needs_admin
from utils.error_handlers import AuthorizationError

SVC = "services.memory_service"


@pytest.mark.parametrize("stored,new,expected", [
    (None, 100, True), (100, 50, True), (100, 100, False), (100, 200, False), (100, None, False), (None, None, False),
])
def test_cap_needs_admin(stored, new, expected):
    assert _cap_needs_admin(stored, new) is expected


def test_update_denied_before_touching_the_memory():
    memory = MagicMock(max_facts=None)
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.get_by_id_and_app_id.return_value = memory
        with pytest.raises(AuthorizationError):
            MemoryService.update_memory(MagicMock(), 1, 2, MemoryUpdateSchema(max_facts=100))
        repo.update.assert_not_called()
    assert memory.max_facts is None


def test_update_unknown_memory_is_none_before_role_check():
    with patch(f"{SVC}.MemoryRepository") as repo:
        repo.get_by_id_and_app_id.return_value = None
        assert MemoryService.update_memory(MagicMock(), 1, 2, MemoryUpdateSchema(max_facts=100)) is None


def test_create_with_cap_denied_first():
    data = MemoryCreateSchema(name="n", embedding_service_id=1, extraction_prompt="x", scope="user", max_facts=100)
    with patch(f"{SVC}.MemoryService._check_embedding_service") as chk:
        with pytest.raises(AuthorizationError, match="enable or lower the fact cap"):
            MemoryService.create_memory(MagicMock(), 1, data)
        chk.assert_not_called()


def test_list_visible_facts_maps_valid_score_and_recalls_or_null():
    meta = [{"score": 5, "recall_count": 2, "silo_key": "1"}, {}, {"score": "x", "recall_count": -1}, {"score": True}]
    rows = [(f"i{i}", "t", m) for i, m in enumerate(meta)]
    silo = SimpleNamespace(silo_id=1, vector_db_type="QDRANT")
    with patch(f"{SVC}.MemoryRepository") as repo, patch(f"{SVC}.MemorySiloService") as sil, \
            patch(f"{SVC}.MemoryService._visible_silo", return_value=silo):
        repo.get_by_id_and_app_id.return_value = SimpleNamespace(memory_id=1, scope="user")
        repo.get_agent_names.return_value = {}
        sil.list_facts.return_value = (rows, None)
        page = MemoryService.list_visible_facts(MagicMock(), 1, 1, 1, True, 10, None)
    assert [(i.score, i.recall_count) for i in page.items] == [(5, 2), (None, None), (None, None), (None, None)]
