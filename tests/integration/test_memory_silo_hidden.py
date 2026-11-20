"""Agent-memory silos (``Silo.memory_id`` set) are as hidden as conversation temp silos (AD-2), and the reserved
silo type ``MEMORY`` can't be set through user-facing writes."""
from datetime import datetime

import pytest

from models.app import App
from models.silo import Silo, SiloType
from tests.factories import (
    AgentFactory, APIKeyFactory, AppFactory, EmbeddingServiceFactory, MemoryFactory, SiloFactory, UserFactory,
    configure_factories,
)
from tests.integration.routers.internal._eos_helpers import headers_for


@pytest.fixture
def scene(db):
    configure_factories(db)
    owner = UserFactory()
    app = AppFactory(owner=owner)
    emb = EmbeddingServiceFactory(app=app)
    db.flush()
    memory = MemoryFactory(app=app, embedding_service=emb)
    db.flush()
    hidden = SiloFactory(app=app, silo_type=SiloType.MEMORY.value, memory_id=memory.memory_id, user_id=owner.user_id,
                         embedding_service_id=emb.service_id)
    visible = SiloFactory(app=app, embedding_service_id=emb.service_id)
    key = APIKeyFactory(app=app, user=owner)
    db.flush()
    scene = dict(app_id=app.app_id, emb=emb.service_id, hidden=hidden.silo_id, visible=visible.silo_id,
                 owner=headers_for(owner), key={"X-API-KEY": key.key})
    db.commit()
    return scene


def test_hidden_from_lists_and_counters_and_used_by(client, db, scene):
    from repositories.app_repository import AppRepository
    from services.service_lifecycle_service import ServiceLifecycleService

    app = scene["app_id"]
    internal = client.get(f"/internal/apps/{app}/silos/", headers=scene["owner"])
    public = client.get(f"/public/v1/app/{app}/silos/", headers=scene["key"])
    assert internal.status_code == public.status_code == 200
    assert [s["silo_id"] for s in internal.json()] == [scene["visible"]]
    assert [s["silo_id"] for s in public.json()["silos"]] == [scene["visible"]]
    assert [s.silo_id for s in AppRepository(db).get_silos_by_app_id(app, visible_only=True)] == [scene["visible"]]
    usage = ServiceLifecycleService.get_usage(db, "embedding", scene["emb"], app)
    assert [s.silo_id for s in usage.silos] == [scene["visible"]]


def test_by_id_requests_answer_404(client, db, scene):
    app, silo = scene["app_id"], scene["hidden"]
    s, p = f"/internal/apps/{app}/silos/{silo}", f"/public/v1/app/{app}/silos/{silo}"
    calls = [
        ("GET", s, {}), ("PUT", s, {"json": {"name": "x"}}), ("DELETE", s, {}), ("POST", s + "/export", {}),
        ("POST", s + "/search", {"json": {"query": "q"}}), ("POST", s + "/documents/count", {"json": {}}),
    ]
    for method, url, kw in calls:
        assert client.request(method, url, headers=scene["owner"], **kw).status_code == 404, (method, url)
    public_calls = [
        ("GET", p, {}), ("PUT", p, {"json": {"name": "x"}}), ("DELETE", p, {}),
        ("POST", p + "/search", {"json": {"query": "q"}}),
        ("POST", p + "/docs/index", {"json": {"content": "planted"}}), ("GET", p + "/media", {}),
        ("POST", p + "/media/youtube", {"json": {"url": "https://youtu.be/x"}}),
        ("POST", p + "/docs/index-file", {"files": {"file": ("n.txt", b"planted", "text/plain")}}),
    ]
    for method, url, kw in public_calls:
        assert client.request(method, url, headers=scene["key"], **kw).status_code == 404, (method, url)
    db.expire_all()
    assert db.get(Silo, silo) is not None


def test_an_agent_cannot_be_pointed_at_a_memory_silo(client, db, scene):
    from models.agent import Agent
    from tests.factories import AIServiceFactory

    app_id = scene["app_id"]
    ai = AIServiceFactory(app=db.get(App, app_id))
    agent = AgentFactory(app=db.get(App, app_id))
    db.flush()
    resp = client.post(
        f"/internal/apps/{app_id}/agents/{agent.agent_id}", headers=scene["owner"],
        json={"name": agent.name, "type": "agent", "description": "d", "system_prompt": "p",
              "service_id": ai.service_id, "silo_id": scene["hidden"]},
    )
    assert resp.status_code in (400, 404, 422), resp.text
    assert "silo_id" in resp.text
    db.expire_all()
    assert db.get(Agent, agent.agent_id).silo_id is None


@pytest.mark.parametrize("surface", ["internal", "public"])
@pytest.mark.parametrize("silo_type", [SiloType.MEMORY.value, " memory "])
def test_reserved_type_is_rejected_on_create_and_update(client, scene, surface, silo_type):
    app = scene["app_id"]
    headers = scene["owner"] if surface == "internal" else scene["key"]
    base = f"/internal/apps/{app}/silos" if surface == "internal" else f"/public/v1/app/{app}/silos"
    created = client.post(base + "/", headers=headers, json={"name": "sneaky", "type": silo_type})
    assert created.status_code == 422, created.text
    updated = client.put(f"{base}/{scene['visible']}", headers=headers, json={"name": "sneaky", "type": silo_type})
    assert updated.status_code == 422, updated.text


def test_importing_a_memory_type_yields_custom(db, scene):
    from schemas.export_schemas import ExportMetadataSchema, ExportSiloSchema, SiloExportFileSchema
    from schemas.import_schemas import ConflictMode
    from services.silo_import_service import SiloImportService

    def export(name):
        return SiloExportFileSchema(
            metadata=ExportMetadataSchema(export_version="1.0.0", export_date=datetime.now()),
            silo=ExportSiloSchema(name=name, type=SiloType.MEMORY.value, vector_db_type="PGVECTOR"),
        )

    service = SiloImportService(db)
    created = service.import_silo(export("imported"), scene["app_id"], ConflictMode.FAIL,
                                  selected_embedding_service_id=scene["emb"])
    assert db.get(Silo, created.component_id).silo_type == "CUSTOM"
    service.import_silo(export("imported"), scene["app_id"], ConflictMode.OVERRIDE,
                        selected_embedding_service_id=scene["emb"])
    assert db.get(Silo, created.component_id).silo_type == "CUSTOM"


def test_chat_options_do_not_offer_the_memory_silo(client, db, scene):
    from models.ai_service import AIService  # noqa: F401  (ensures mappers are loaded)

    resp = client.get(f"/internal/apps/{scene['app_id']}/chat/options", headers=scene["owner"])
    assert resp.status_code == 200, resp.text
    ids = [s["silo_id"] for s in resp.json()["silos"]]
    assert scene["hidden"] not in ids and scene["visible"] in ids


def test_agent_import_with_a_memory_silo_selected_does_not_attach_it(db, scene):
    from tests.factories import AIServiceFactory

    ai = AIServiceFactory(app=db.get(App, scene["app_id"]))
    db.flush()
    from models.agent import Agent
    from schemas.export_schemas import AgentExportFileSchema, ExportAgentSchema, ExportMetadataSchema
    from schemas.import_schemas import ConflictMode
    from services.agent_import_service import AgentImportService

    export = AgentExportFileSchema(
        metadata=ExportMetadataSchema(export_version="1.0.0", export_date=datetime.now()),
        agent=ExportAgentSchema(name="imported-agent"),
    )
    summary = AgentImportService(db).import_agent(
        export_data=export, app_id=scene["app_id"], conflict_mode=ConflictMode.FAIL,
        selected_ai_service_id=ai.service_id, selected_silo_id=scene["hidden"], import_bundled_silo=False, import_bundled_output_parser=False,
        import_bundled_mcp_configs=False, import_bundled_agent_tools=False,
    )
    assert db.get(Agent, summary.component_id).silo_id is None
    assert any("not found" in w for w in summary.warnings)
