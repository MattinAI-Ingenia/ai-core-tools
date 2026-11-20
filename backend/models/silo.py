from sqlalchemy import Column, Integer, String, Text, Boolean, ForeignKey, DateTime, CheckConstraint, Index, text
from sqlalchemy.orm import relationship
from db.database import Base
from enum import Enum
from datetime import datetime
from typing import Optional

class SiloType(Enum):
    CUSTOM = "CUSTOM"
    REPO = "REPO"
    DOMAIN = "DOMAIN"
    SHAREPOINT = "SHAREPOINT"
    MEMORY = "MEMORY"

    @staticmethod
    def is_reserved(value: Optional[str]) -> bool:
        """Whether ``value`` is the reserved MEMORY type (only the memory code may set it)."""
        return value is not None and value.strip().upper() == SiloType.MEMORY.value
    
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
    embedding_service_id = Column(Integer, ForeignKey('embedding_service.service_id'), nullable=True)
    embedding_service = relationship('EmbeddingService', uselist=False)
    # Media (video/audio) indexing: transcription is required to index media into this silo,
    # the video service (supports_video) optionally adds visual analysis. Configured from the
    # silo itself or from the repository that owns it.
    transcription_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    video_ai_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'), nullable=True)
    transcription_service = relationship('AIService', foreign_keys=[transcription_service_id])
    video_ai_service = relationship('AIService', foreign_keys=[video_ai_service_id])
    vector_db_type = Column(String(45), default='PGVECTOR')

    is_frozen = Column(Boolean, default=False, nullable=False)
    agents = relationship('Agent', lazy=True)
    repository = relationship('Repository', back_populates='silo')
    domain = relationship('Domain', back_populates='silo') 

    # Memory materialisation (silo_type MEMORY). user_id keeps default NO ACTION on purpose (D-6):
    # erasure is explicit in UserService.delete_user, never turning a private silo into an open one.
    memory_id = Column(Integer, ForeignKey('Memory.memory_id'), nullable=True)
    user_id = Column(Integer, ForeignKey('User.user_id'), nullable=True)
    external_id = Column(String(64), nullable=True)  # sha256 hex
    memory = relationship('Memory', back_populates='silos')

    __table_args__ = (
        CheckConstraint('NOT (user_id IS NOT NULL AND external_id IS NOT NULL)',
                        name='ck_silo_memory_user_not_both_external'),
        CheckConstraint("(COALESCE(silo_type, '') = 'MEMORY') = (memory_id IS NOT NULL)",
                        name='ck_silo_memory_type_consistency'),
        CheckConstraint('memory_id IS NOT NULL OR (user_id IS NULL AND external_id IS NULL)',
                        name='ck_silo_memory_keys_require_memory'),
        Index('uq_silo_memory_user', 'memory_id', 'user_id', unique=True,
              postgresql_where=text('user_id IS NOT NULL'),
              sqlite_where=text('user_id IS NOT NULL')),
        Index('uq_silo_memory_external', 'memory_id', 'external_id', unique=True,
              postgresql_where=text('external_id IS NOT NULL'),
              sqlite_where=text('external_id IS NOT NULL')),
        Index('uq_silo_memory_open', 'memory_id', unique=True,
              postgresql_where=text('memory_id IS NOT NULL AND user_id IS NULL AND external_id IS NULL'),
              sqlite_where=text('memory_id IS NOT NULL AND user_id IS NULL AND external_id IS NULL')),
        Index('ix_silo_memory_id', 'memory_id',
              postgresql_where=text('memory_id IS NOT NULL'),
              sqlite_where=text('memory_id IS NOT NULL')),
        Index('ix_silo_user_id', 'user_id',
              postgresql_where=text('user_id IS NOT NULL'),
              sqlite_where=text('user_id IS NOT NULL')),
    )
