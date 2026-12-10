"""Unit tests for the memory request schemas."""
import pytest
from pydantic import ValidationError

from schemas.memory_schemas import MemoryCreateSchema, MemoryUpdateSchema


def _create(**kw):
    base = dict(name="Prefs", scope="user", embedding_service_id=1, extraction_prompt="Extract facts.")
    base.update(kw)
    return MemoryCreateSchema(**base)


def test_create_defaults_and_trim():
    m = _create(name="  My Memory-1 ", extraction_prompt="  hi  ")
    assert (m.name, m.extraction_prompt) == ("My Memory-1", "hi")
    assert (m.write_every_n_turns, m.recall_k, m.context_turns, m.ai_service_id) == (5, 5, 2, None)


@pytest.mark.parametrize("prompt", ["", "   ", "x" * 10001])
def test_create_rejects_bad_prompt(prompt):
    with pytest.raises(ValidationError):
        _create(extraction_prompt=prompt)


def test_create_requires_prompt():
    with pytest.raises(ValidationError):
        MemoryCreateSchema(name="a", scope="user", embedding_service_id=1)


@pytest.mark.parametrize("name", ["", "   ", "-x", "a" * 101, "bad/name", "x;y"])
def test_create_rejects_bad_name(name):
    with pytest.raises(ValidationError):
        _create(name=name)


@pytest.mark.parametrize("field,bad", [("write_every_n_turns", 0), ("write_every_n_turns", 101),
                                       ("recall_k", 0), ("recall_k", 21), ("context_turns", -1),
                                       ("context_turns", 11)])
def test_bounds(field, bad):
    with pytest.raises(ValidationError):
        _create(**{field: bad})
    with pytest.raises(ValidationError):
        MemoryUpdateSchema(**{field: bad})


def test_scope_and_update_validation():
    with pytest.raises(ValidationError):
        _create(scope="global")
    assert MemoryUpdateSchema(name=" ok ").name == "ok"
    with pytest.raises(ValidationError):
        MemoryUpdateSchema(name="no/good")
    with pytest.raises(ValidationError):
        MemoryUpdateSchema(extraction_prompt="  ")


def test_update_distinguishes_null_ai_service():
    assert "ai_service_id" not in MemoryUpdateSchema().model_fields_set
    explicit = MemoryUpdateSchema(ai_service_id=None)
    assert "ai_service_id" in explicit.model_fields_set and explicit.ai_service_id is None


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        _create(app_id=999)
    with pytest.raises(ValidationError):
        MemoryUpdateSchema(app_id=999)


def test_blank_description_becomes_none():
    assert _create(description="   ").description is None
    assert _create(description="  x ").description == "x"
    assert MemoryUpdateSchema(description="   ").description is None
