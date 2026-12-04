import re
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Letters, digits, spaces, dot, dash, underscore; must start with an alphanumeric.
_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9 ._-]*$')
_MAX_PROMPT_CHARS = 10000

MemoryAccess = Literal['read', 'write', 'read_write']


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    """Trim; a blank description is stored as NULL."""
    return (value.strip() or None) if value is not None else None


def _clean_name(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 100 or not _NAME_RE.match(value):
        raise ValueError("name must be 1-100 chars: letters, digits, spaces, '.', '_' or '-'")
    return value


def _clean_prompt(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= _MAX_PROMPT_CHARS:
        raise ValueError(f"extraction_prompt must be 1-{_MAX_PROMPT_CHARS} chars after trimming")
    return value


class MemoryCreateSchema(BaseModel):
    """Create a memory. ``extraction_prompt`` is required (the UI preloads the default; no silent substitution)."""
    name: str
    description: Optional[str] = Field(default=None, max_length=2000)
    scope: Literal['user', 'open']
    vector_db_type: Literal['PGVECTOR', 'QDRANT'] = 'PGVECTOR'
    embedding_service_id: int
    ai_service_id: Optional[int] = None
    extraction_prompt: str
    recall_k: int = Field(default=5, ge=1, le=20)
    write_every_n_turns: int = Field(default=5, ge=1, le=100)
    idle_flush_hours: int = Field(default=1, ge=0, le=48)
    context_retention_days: int = Field(default=7, ge=3, le=365)
    default_access: MemoryAccess = 'read_write'

    model_config = ConfigDict(extra='forbid')

    _check_name = field_validator('name')(_clean_name)
    _check_prompt = field_validator('extraction_prompt')(_clean_prompt)
    _check_description = field_validator('description')(_blank_to_none)


class MemoryUpdateSchema(BaseModel):
    """Update a memory (all fields optional).

    scope/vector_db_type/embedding_service_id are immutable: sending a different value is rejected
    (the same value is accepted). An explicit ``ai_service_id: null`` removes the override
    (distinguish with ``model_fields_set``). ``default_access``, ``idle_flush_hours`` and
    ``context_retention_days`` omitted or null keep the stored value.
    """
    name: Optional[str] = None
    description: Optional[str] = Field(default=None, max_length=2000)
    scope: Optional[Literal['user', 'open']] = None
    vector_db_type: Optional[Literal['PGVECTOR', 'QDRANT']] = None
    embedding_service_id: Optional[int] = None
    ai_service_id: Optional[int] = None
    extraction_prompt: Optional[str] = None
    recall_k: Optional[int] = Field(default=None, ge=1, le=20)
    write_every_n_turns: Optional[int] = Field(default=None, ge=1, le=100)
    idle_flush_hours: Optional[int] = Field(default=None, ge=0, le=48)
    context_retention_days: Optional[int] = Field(default=None, ge=3, le=365)
    default_access: Optional[MemoryAccess] = None

    model_config = ConfigDict(extra='forbid')

    _check_description = field_validator('description')(_blank_to_none)

    @field_validator('name')
    @classmethod
    def _check_name(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else _clean_name(value)

    @field_validator('extraction_prompt')
    @classmethod
    def _check_prompt(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else _clean_prompt(value)


class MemoryAgentRefSchema(BaseModel):
    """Agent linked to a memory."""
    agent_id: int
    name: Optional[str] = None
    access: Optional[MemoryAccess] = None  # the link's own value; null = inherits the memory's default_access
    effective_access: MemoryAccess


class MemoryListItemSchema(BaseModel):
    """Memory summary for list views."""
    memory_id: int
    name: str
    description: Optional[str] = None
    scope: str
    vector_db_type: str
    embedding_service_id: int
    ai_service_id: Optional[int] = None
    recall_k: int
    write_every_n_turns: int
    idle_flush_hours: int
    context_retention_days: int
    default_access: MemoryAccess
    silo_count: int = 0
    agent_count: int = 0
    create_date: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class MemoryDetailSchema(MemoryListItemSchema):
    """Full memory including the extraction prompt and the agents using it."""
    extraction_prompt: str
    update_date: Optional[datetime] = None
    agents: List[MemoryAgentRefSchema] = Field(default_factory=list)


class MemoryFactSchema(BaseModel):
    """One stored fact of the caller's visible silo."""
    id: str
    text: str
    created_at: Optional[datetime] = None
    agent_id: Optional[int] = None
    agent_name: Optional[str] = None


class MemoryFactUpdateSchema(BaseModel):
    """Replace the text of one fact (re-embedded on save; the id and metadata are kept)."""
    text: str = Field(min_length=1, max_length=500)

    @field_validator('text')
    @classmethod
    def _clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


class MemoryFactsPageSchema(BaseModel):
    """A keyset page of facts (ascending fact id; not chronological)."""
    scope: Literal['user', 'open']
    can_delete: bool
    can_edit: bool
    items: List[MemoryFactSchema] = Field(default_factory=list)
    next_cursor: Optional[str] = None


class DefaultPromptSchema(BaseModel):
    """Default extraction prompt (system_defaults.yaml)."""
    extraction_prompt: str
