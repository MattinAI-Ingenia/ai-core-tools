"""Public chat ``memories`` / ``exclude_from_memory`` form fields (AC-11, AC-29, AC-30, AC-33).

The execution service is mocked: these tests check validation (422 before the turn) and the
``memory_identity`` handed to it.
"""
import hashlib
import json
from unittest.mock import AsyncMock, patch

import pytest

from tests.factories import AppFactory, EmbeddingServiceFactory, MemoryFactory, configure_factories

RESULT = {"response": "ok", "conversation_id": 1,
          "metadata": {"agent_name": "T", "agent_type": "agent", "files_processed": 0, "has_memory": False}}
EXEC = "services.agent_execution_service.AgentExecutionService.execute_agent_chat_with_file_refs"
FILES = "services.file_management_service.FileManagementService.resolve_chat_files"


def _sha(v: str) -> str:
    return hashlib.sha256(v.encode()).hexdigest()


@pytest.fixture
def mems(db, fake_app):
    configure_factories(db)
    emb = EmbeddingServiceFactory(app=fake_app)
    db.flush()
    m = MemoryFactory(app=fake_app, embedding_service=emb, name="Prefs", scope="user")
    db.flush()
    return {"prefs": m.memory_id}


def _post(client, fake_app, fake_agent, fake_api_key, data, path="/call"):
    data = {"message": "hi", **data}
    with patch(EXEC, new=AsyncMock(return_value=RESULT)) as ex, \
            patch(FILES, new=AsyncMock(return_value=[])):
        resp = client.post(f"/public/v1/app/{fake_app.app_id}/chat/{fake_agent.agent_id}{path}", data=data,
                           headers={"X-API-KEY": fake_api_key.key})
    return resp, ex


def _identity(ex):
    return ex.call_args.kwargs["user_context"]["memory_identity"]


INVALID = [
    "not json", "[]", '"x"', json.dumps({"Prefs": 5}), json.dumps({"Prefs": None}),
    json.dumps({"Prefs": "x" * 256}), json.dumps({"ghost-name": "a"}), json.dumps({"ghost": ""}),
    json.dumps({f"m{i}": "a" for i in range(21)}),
    '{"Prefs": "a", "prefs": "b"}',  # names differing only by case
    r'{"Pre\u0000fs": "a"}',  # NUL in the name
    r'{"Pre\ud800fs": "a"}',  # lone surrogate in the name
    json.dumps({"n" * 101: "a"}),
    '{"Prefs": "' + "a" * 17000 + '"}',  # oversize raw
    '{"Prefs": ' + "9" * 5000 + "}",  # int-digit limit
]


@pytest.mark.parametrize("raw", INVALID)
def test_invalid_memories_422_and_no_turn(client, fake_app, fake_agent, fake_api_key, mems, raw):
    resp, ex = _post(client, fake_app, fake_agent, fake_api_key, {"memories": raw})
    assert resp.status_code == 422
    assert "ghost" not in resp.text and "xxxx" not in resp.text and "Prefs" not in resp.text
    ex.assert_not_called()


@pytest.mark.parametrize("raw", INVALID[::4])
def test_invalid_memories_422_on_stream(client, fake_app, fake_agent, fake_api_key, mems, raw):
    resp, _ = _post(client, fake_app, fake_agent, fake_api_key, {"memories": raw}, path="/call/stream")
    assert resp.status_code == 422


def test_case_insensitive_and_hashed(client, fake_app, fake_agent, fake_api_key, mems):
    resp, ex = _post(client, fake_app, fake_agent, fake_api_key, {"memories": json.dumps({"pReFs": "a"})})
    assert resp.status_code == 200, resp.text
    ident = _identity(ex)
    assert ident == {"external_ids": {mems["prefs"]: _sha("a")}, "exclude": None}
    assert isinstance(next(iter(ident["external_ids"])), int)


def test_distinct_external_ids_distinct_keys(client, fake_app, fake_agent, fake_api_key, mems):
    keys = set()
    for ext in ("a", "b", "5"):
        _, ex = _post(client, fake_app, fake_agent, fake_api_key, {"memories": json.dumps({"Prefs": ext})})
        keys.add(_identity(ex)["external_ids"][mems["prefs"]])
    assert len(keys) == 3 and _sha("5") in keys


def test_empty_external_id_for_existing_name_is_omitted_and_no_field_gives_empty_identity(client, fake_app, fake_agent, fake_api_key, mems):
    _, ex = _post(client, fake_app, fake_agent, fake_api_key, {"memories": json.dumps({"Prefs": "  "})})
    assert _identity(ex) == {"external_ids": {}, "exclude": None}
    _, ex = _post(client, fake_app, fake_agent, fake_api_key, {})
    assert _identity(ex) == {"external_ids": {}, "exclude": None}


def test_name_of_other_app_is_unknown(client, db, fake_app, fake_agent, fake_api_key, mems):
    other = AppFactory()
    emb = EmbeddingServiceFactory(app=other)
    db.flush()
    MemoryFactory(app=other, embedding_service=emb, name="Foreign")
    db.flush()
    resp, ex = _post(client, fake_app, fake_agent, fake_api_key, {"memories": json.dumps({"Foreign": "a"})})
    assert resp.status_code == 422
    ex.assert_not_called()


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False), (None, None)])
def test_exclude_from_memory_forwarded(client, fake_app, fake_agent, fake_api_key, mems, value, expected):
    data = {} if value is None else {"exclude_from_memory": value}
    resp, ex = _post(client, fake_app, fake_agent, fake_api_key, data)
    assert resp.status_code == 200
    assert _identity(ex)["exclude"] is expected


def test_stream_validates_too(client, fake_app, fake_agent, fake_api_key, mems):
    resp, _ = _post(client, fake_app, fake_agent, fake_api_key, {"memories": "[]"}, path="/call/stream")
    assert resp.status_code == 422


def test_existing_memory_not_linked_to_agent_is_accepted(client, fake_app, fake_agent, fake_api_key, mems):
    # "Prefs" exists in the App but is not associated with fake_agent: accepted (200), ignored at resolve time.
    resp, _ = _post(client, fake_app, fake_agent, fake_api_key, {"memories": json.dumps({"Prefs": "a"})})
    assert resp.status_code == 200


def test_foreign_conversation_404(client, db, fake_app, fake_agent, fake_api_key, mems):
    fake_agent.has_memory = True
    db.flush()
    resp, ex = _post(client, fake_app, fake_agent, fake_api_key, {"conversation_id": "2147483000"})
    assert resp.status_code == 404
    ex.assert_not_called()
