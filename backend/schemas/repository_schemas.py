from schemas.service_lifecycle_schemas import ServiceHealthSchema, ServiceLifecycleWarningSchema
from schemas.indexing_schemas import IndexingOptionsSchema, IndexingSettingsInput
from schemas.media_schemas import MediaResponse
from pydantic import BaseModel, ConfigDict, model_validator
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime


class MetadataFieldSchema(BaseModel):
    """Schema for metadata field information"""
    name: str
    type: str
    description: str


class RepositoryListItemSchema(BaseModel):
    """Schema for repository list items"""
    repository_id: int
    name: str
    type: Optional[str] = None
    status: Optional[str] = None
    created_at: Optional[datetime] = None
    resource_count: int
    vector_db_type: Optional[str] = None
    lifecycle_warnings: List[ServiceLifecycleWarningSchema] = []
    # Last recorded failure of the repository's silo's services / index (service-failure warnings).
    silo_health: ServiceHealthSchema = ServiceHealthSchema()

    model_config = ConfigDict(from_attributes=True)


class AzureBlobSourceSchema(BaseModel):
    """The non-secret shape of ``Repository.azure_blob_source``.

    Defining the fields explicitly (not as ``Dict[str, Any]``) makes the
    no-secrets guarantee structural: whatever dict reaches the column, the
    detail API can only ever serialize these keys — a stray ``sas_token``
    cannot leak through.

    ``prefixes`` was renamed from a single ``prefix`` in the same branch that
    introduced the feature (nothing ever shipped), so a pre-rename row's
    ``prefix`` key is mapped to a one-element ``prefixes`` here rather than
    silently dropped — otherwise an Update on such a repository would scan
    the whole container instead of the previously persisted subset.
    """

    account_url: str
    container: str
    prefixes: Optional[List[str]] = None
    name_excludes: Optional[List[str]] = None
    auth_mode: str

    @model_validator(mode='before')
    @classmethod
    def _map_legacy_prefix(cls, data):
        if isinstance(data, dict) and data.get('prefix') and not data.get('prefixes'):
            data = {**data, 'prefixes': [data['prefix']]}
        return data


class RepositoryDetailSchema(BaseModel):
    """Schema for detailed repository information"""
    repository_id: int
    name: str
    type: Optional[str] = None
    status: Optional[str] = None
    created_at: Optional[datetime] = None
    resources: List[Dict[str, Any]]
    folders: List[Dict[str, Any]] = []
    embedding_services: List[Dict[str, Any]]
    embedding_service_id: Optional[int] = None
    silo_id: Optional[int] = None
    vector_db_type: Optional[str] = None
    lightrag_vector_db_type: Optional[str] = None
    vector_db_options: List[Dict[str, Any]] = []
    metadata_fields: Optional[List[MetadataFieldSchema]] = []
    media: List[MediaResponse] = []
    ai_services: List[Dict[str, Any]] = []
    transcription_service_id: Optional[int] = None
    video_ai_service_id: Optional[int] = None
    indexing_service_id: Optional[int] = None  # legacy alias for extract_service_id
    # LightRAG 2026.05 role-specific LLM configuration
    extract_service_id: Optional[int] = None
    keywords_service_id: Optional[int] = None
    vlm_service_id: Optional[int] = None
    total_indexing_duration_seconds: Optional[float] = None
    # LightRAG extraction config, read back from the silo. Returned so the UI can
    # SHOW what a repository was indexed with: it was previously write-only
    # (present on CreateUpdateRepositorySchema but not here), so the edit form
    # fell back to its hardcoded defaults and displayed 1200/100/fixed_token for
    # a silo actually running 2000/300/paragraph_semantic — plausible and wrong.
    lightrag_chunk_strategy: Optional[str] = None
    lightrag_chunk_token_size: Optional[int] = None
    lightrag_chunk_overlap_token_size: Optional[int] = None
    lightrag_language: Optional[str] = None
    lightrag_entity_extract_max_gleaning: Optional[int] = None
    lightrag_max_source_ids_per_entity: Optional[int] = None
    lightrag_max_source_ids_per_relation: Optional[int] = None
    lightrag_entity_types: Optional[str] = None
    lightrag_entity_types_mode: Optional[str] = None
    # Last successfully-validated Azure Blob source (account_url, container,
    # prefixes, auth_mode — never the SAS token) for the "Actualizar desde
    # Azure Blob" button; None until a first ingestion run has succeeded.
    azure_blob_source: Optional[AzureBlobSourceSchema] = None
    # True once something has been indexed: the fields above shaped how entities
    # were extracted, so they must stop changing (see is_lightrag_config_locked).
    lightrag_config_locked: bool = False

    # Indexing settings of the repository's silo and what the form can choose from
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    pdf_loader: Optional[str] = None
    pdf_loader_options: Dict[str, Any] = {}
    indexing_options: Optional[IndexingOptionsSchema] = None
    # Recorded failures of the services the repository's silo uses (e.g. a revoked API key)
    service_warnings: List[str] = []
    lifecycle_warnings: List[ServiceLifecycleWarningSchema] = []

    model_config = ConfigDict(from_attributes=True)


class CreateRepositorySchema(IndexingSettingsInput):
    """Schema for creating a new repository (vector_db_type is settable on creation only)"""
    name: str
    type: Optional[str] = None
    status: Optional[str] = None
    embedding_service_id: Optional[int] = None
    vector_db_type: Optional[str] = None
    lightrag_vector_db_type: Optional[str] = None
    transcription_service_id: Optional[int] = None
    video_ai_service_id: Optional[int] = None
    indexing_service_id: Optional[int] = None  # legacy alias for extract_service_id
    # LightRAG 2026.05 role-specific LLM configuration
    extract_service_id: Optional[int] = None
    keywords_service_id: Optional[int] = None
    vlm_service_id: Optional[int] = None
    # LightRAG chunking config (forwarded to the auto-created silo)
    lightrag_chunk_strategy: Optional[str] = None
    lightrag_chunk_token_size: Optional[int] = None
    lightrag_chunk_overlap_token_size: Optional[int] = None
    lightrag_language: Optional[str] = None
    lightrag_entity_extract_max_gleaning: Optional[int] = None
    lightrag_max_source_ids_per_entity: Optional[int] = None
    lightrag_max_source_ids_per_relation: Optional[int] = None
    lightrag_entity_types: Optional[str] = None
    lightrag_entity_types_mode: Optional[Literal['infer', 'manual']] = None


class UpdateRepositorySchema(IndexingSettingsInput):
    """Schema for updating an existing repository (vector_db_type is immutable after creation)"""
    name: str
    type: Optional[str] = None
    status: Optional[str] = None
    embedding_service_id: Optional[int] = None
    transcription_service_id: Optional[int] = None
    video_ai_service_id: Optional[int] = None
    indexing_service_id: Optional[int] = None  # legacy alias for extract_service_id
    # Absent before, so Pydantic dropped them from every update: the form sent
    # them and the backend never saw them. What a silo will accept is decided by
    # SiloService.is_lightrag_config_locked, not here.
    extract_service_id: Optional[int] = None
    keywords_service_id: Optional[int] = None
    vlm_service_id: Optional[int] = None
    lightrag_vector_db_type: Optional[str] = None
    lightrag_chunk_strategy: Optional[str] = None
    lightrag_chunk_token_size: Optional[int] = None
    lightrag_chunk_overlap_token_size: Optional[int] = None
    lightrag_language: Optional[str] = None
    lightrag_entity_extract_max_gleaning: Optional[int] = None
    lightrag_max_source_ids_per_entity: Optional[int] = None
    lightrag_max_source_ids_per_relation: Optional[int] = None
    lightrag_entity_types: Optional[str] = None
    lightrag_entity_types_mode: Optional[Literal['infer', 'manual']] = None


# Backward-compatible alias used by internal callers that haven't been updated yet
CreateUpdateRepositorySchema = CreateRepositorySchema


class RepositorySearchSchema(BaseModel):
    """Schema for searching within a repository"""
    query: str
    limit: Optional[int] = 10
    filter_metadata: Optional[Dict[str, Any]] = None
