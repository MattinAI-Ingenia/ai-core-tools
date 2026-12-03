from sqlalchemy import JSON, Column, Integer, String, Text, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from db.database import Base
from enum import Enum
from datetime import datetime

class SiloType(Enum):
    CUSTOM = "CUSTOM"
    REPO = "REPO"
    DOMAIN = "DOMAIN"
    SHAREPOINT = "SHAREPOINT"
    
class Silo(Base):
    __tablename__ = 'Silo'
    silo_id = Column(Integer, primary_key=True)
    name = Column(String(255))
    description = Column(Text)
    create_date = Column(DateTime, default=datetime.now)
    status = Column(String(45))
    silo_type = Column(String(45))  # Store as String in DB
    app_id = Column(Integer, ForeignKey('App.app_id'))
    app = relationship('App', back_populates='silos')
    fixed_metadata = Column(Boolean, default=False)
    metadata_definition_id = Column(Integer, ForeignKey('OutputParser.parser_id'), nullable=True)
    metadata_definition = relationship('OutputParser', uselist=False)
    embedding_service_id = Column(Integer, ForeignKey('embedding_service.service_id', ondelete='SET NULL'), nullable=True)
    embedding_service = relationship('EmbeddingService', uselist=False)
    indexing_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    indexing_service = relationship('AIService', uselist=False, foreign_keys=[indexing_service_id])

    # LightRAG 2026.05 role-specific LLM configuration. Each role is an
    # independent AIService so operators can size models per task
    # (small/fast for KEYWORDS, mid-tier for EXTRACT, large for QUERY,
    # multimodal for VLM). ``indexing_service_id`` above is kept as a
    # legacy alias that maps to ``extract_service_id``.
    query_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    query_service = relationship('AIService', uselist=False, foreign_keys=[query_service_id])
    extract_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    extract_service = relationship('AIService', uselist=False, foreign_keys=[extract_service_id])
    keywords_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    keywords_service = relationship('AIService', uselist=False, foreign_keys=[keywords_service_id])
    vlm_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    vlm_service = relationship('AIService', uselist=False, foreign_keys=[vlm_service_id])

    # Media (video/audio) indexing: transcription is required to index media into this silo,
    # the video service (supports_video) optionally adds visual analysis. Configured from the
    # silo itself or from the repository that owns it.
    transcription_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    video_ai_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    transcription_service = relationship('AIService', foreign_keys=[transcription_service_id])
    video_ai_service = relationship('AIService', foreign_keys=[video_ai_service_id])
    vector_db_type = Column(String(45), default='PGVECTOR')
    # Indexing settings (tools/document_loaders): chunking applies to every file type and to raw
    # content; the PDF loader and its options only to PDFs. Changing them affects what is indexed
    # from then on (existing chunks stay until reindexed). Defaults mirror tools.document_loaders;
    # silos created before migration siloidx001 were set to the previous 1000/200.
    chunk_size = Column(Integer, nullable=False, default=2000, server_default='2000')
    chunk_overlap = Column(Integer, nullable=False, default=400, server_default='400')
    pdf_loader = Column(String(45), nullable=False, default='pymupdf', server_default='pymupdf')
    pdf_loader_options = Column(JSON, nullable=True)

    # Secondary selector used only when vector_db_type == LIGHTRAG.
    # Determines which vector storage backend LightRAG should use.
    lightrag_vector_db_type = Column(String(45), nullable=True, default='QDRANT')

    lightrag_chunk_strategy = Column(String(45), nullable=True)
    lightrag_chunk_token_size = Column(Integer, nullable=True)
    lightrag_chunk_overlap_token_size = Column(Integer, nullable=True)

    # Output language for LightRAG's entity-extraction and query-keyword
    # prompts (addon_params['language']). Set on creation only — changing it
    # later would mix entities extracted in different languages in the same
    # graph. NULL means LightRAG's own default (env SUMMARY_LANGUAGE or English).
    lightrag_language = Column(String(45), nullable=True)

    # Advanced LightRAG indexing settings. Set on creation only — like
    # language, they shape the extraction pipeline, so changing them mid-way
    # would produce an inconsistent graph across old/new documents. NULL
    # falls back to the global default (config.ENTITY_EXTRACT_MAX_GLEANING
    # env var, or LightRAG's own built-in default for the source-ids caps).
    lightrag_entity_extract_max_gleaning = Column(Integer, nullable=True)
    lightrag_max_source_ids_per_entity = Column(Integer, nullable=True)
    lightrag_max_source_ids_per_relation = Column(Integer, nullable=True)

    # Comma-separated entity-type categories for LightRAG's extraction prompt
    # (addon_params['entity_types']). Set on creation only — same rationale as
    # lightrag_language above. NULL falls back to the language-appropriate
    # default (LightRAG's own English default, or this project's Spanish
    # translation of it — see LightRAGStore._build_rag).
    lightrag_entity_types = Column(Text, nullable=True)

    # How lightrag_entity_types gets filled. 'infer' (default for new silos)
    # proposes them from the documents' cover + table of contents before the
    # first index; 'manual' is the historical behaviour (typed in, or NULL to
    # fall back to the language defaults). server_default='manual' so silos
    # created before this column keep behaving exactly as they did.
    lightrag_entity_types_mode = Column(
        String(20), nullable=False, default='infer', server_default='manual'
    )

    # Comma-separated keys of Resource.extra_metadata (the import CSV's columns,
    # e.g. "familia_en,tecnologia") shown next to every source the agent reads, so
    # it knows which product a manual is about. Query-time only: editable at any
    # time. NULL = no labels.
    source_label_fields = Column(Text, nullable=True)

    use_agent_as_query = Column(Boolean, default=False, nullable=False, server_default='false')

    is_frozen = Column(Boolean, default=False, nullable=False)

    # Service-failure health (mirrors ServiceHealthMixin): the last structural failure of
    # the silo itself (e.g. inconsistent LightRAG index), cleared on the next successful
    # query. Service failures of its services live on the services, not here.
    last_error = Column(Text, nullable=True)
    last_error_at = Column(DateTime, nullable=True)

    # In-flight vector rebuild (LightRagRebuildService): 'running' blocks concurrent
    # rebuilds across workers; rebuild_progress holds a {stage, done, total} JSON string.
    rebuild_state = Column(String(16), nullable=True)
    rebuild_progress = Column(Text, nullable=True)

    agents = relationship('Agent', lazy=True)
    repository = relationship('Repository', back_populates='silo')
    domain = relationship('Domain', back_populates='silo') 