"""AgentMemoryRef: the link description is an optional override (0..1000 after strip)."""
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
