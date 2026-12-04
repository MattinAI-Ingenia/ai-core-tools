"""AgentMemoryRef: the link description is an optional override (0..1000 after strip); recall_k and
write_every_n_turns are optional per-agent overrides (null = inherit the memory's value)."""
import pytest
from pydantic import ValidationError

from schemas.agent_schemas import AgentMemoryRef


def test_description_defaults_to_empty_and_is_trimmed():
    assert AgentMemoryRef(memory_id=1).description == ""
    assert AgentMemoryRef(memory_id=1, description="  x ").description == "x"


def test_description_too_long_rejected():
    with pytest.raises(ValidationError):
        AgentMemoryRef(memory_id=1, description="x" * 1001)


def test_null_description_is_blank():
    assert AgentMemoryRef(memory_id=1, description=None).description == ""


def test_overrides_default_to_none_inherit():
    ref = AgentMemoryRef(memory_id=1)
    assert ref.recall_k is None and ref.write_every_n_turns is None


def test_overrides_ranges():
    ref = AgentMemoryRef(memory_id=1, recall_k=20, write_every_n_turns=100)
    assert ref.recall_k == 20 and ref.write_every_n_turns == 100
    with pytest.raises(ValidationError):
        AgentMemoryRef(memory_id=1, recall_k=0)
    with pytest.raises(ValidationError):
        AgentMemoryRef(memory_id=1, recall_k=21)
    with pytest.raises(ValidationError):
        AgentMemoryRef(memory_id=1, write_every_n_turns=0)
    with pytest.raises(ValidationError):
        AgentMemoryRef(memory_id=1, write_every_n_turns=101)


def test_timer_overrides_default_to_none_and_ranges():  # AC-5 (schema)
    ref = AgentMemoryRef(memory_id=1)
    assert ref.idle_flush_hours is None and ref.context_retention_days is None
    ref = AgentMemoryRef(memory_id=1, idle_flush_hours=0, context_retention_days=30)
    assert ref.idle_flush_hours == 0 and ref.context_retention_days == 30
    for field, bad in (("idle_flush_hours", -1), ("idle_flush_hours", 49),
                       ("context_retention_days", 2), ("context_retention_days", 366)):
        with pytest.raises(ValidationError):
            AgentMemoryRef(memory_id=1, **{field: bad})
