from datetime import datetime
from enum import Enum

from sqlalchemy import (
    BigInteger, Column, Identity, Integer, String, Text, DateTime, ForeignKey,
    CheckConstraint, Index, text,
)
from sqlalchemy.orm import relationship

from db.database import Base


class MemoryScope(str, Enum):
    USER = "user"   # one silo per user
    OPEN = "open"   # one silo shared by everyone


class Memory(Base):
    """App-scoped memory definition. Each materialisation is a Silo (silo_type MEMORY)."""
    __tablename__ = 'Memory'
    __table_args__ = (
        Index('uq_memory_app_lower_name', 'app_id', text('lower(name)'), unique=True),
        CheckConstraint('write_every_n_turns BETWEEN 1 AND 100', name='ck_memory_write_every_n_turns'),
        CheckConstraint('recall_k BETWEEN 1 AND 20', name='ck_memory_recall_k'),
        CheckConstraint("scope IN ('user','open')", name='ck_memory_scope'),
        CheckConstraint("default_access IN ('read','write','read_write')", name='ck_memory_default_access'),
        CheckConstraint('idle_flush_hours BETWEEN 0 AND 48', name='ck_memory_idle_flush_hours'),
        CheckConstraint('context_retention_days BETWEEN 3 AND 365', name='ck_memory_context_retention_days'),
    )

    memory_id = Column(Integer, primary_key=True)
    # No cascade: the service deletes a memory's data explicitly when the App is deleted.
    app_id = Column(Integer, ForeignKey('App.app_id'), nullable=False, index=True)
    name = Column(String(100), nullable=False)
    description = Column(Text)
    scope = Column(String(10), nullable=False)  # MemoryScope value
    vector_db_type = Column(String(45), nullable=False, default='PGVECTOR', server_default='PGVECTOR')
    embedding_service_id = Column(Integer, ForeignKey('embedding_service.service_id'),
                                  nullable=False, index=True)
    ai_service_id = Column(Integer, ForeignKey('AIService.service_id', ondelete='SET NULL'),
                           nullable=True, index=True)
    extraction_prompt = Column(Text, nullable=False)
    write_every_n_turns = Column(Integer, nullable=False, default=5, server_default=text('5'))
    idle_flush_hours = Column(Integer, nullable=False, default=1, server_default=text('1'))  # 0 = idle flush off; links with NULL inherit it
    context_retention_days = Column(Integer, nullable=False, default=7, server_default=text('7'))
    recall_k = Column(Integer, nullable=False, default=5, server_default=text('5'))
    default_access = Column(String(10), nullable=False, default='read_write', server_default='read_write')  # read | write | read_write; inherited by links with access NULL
    create_date = Column(DateTime, default=datetime.now)
    update_date = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    app = relationship('App', back_populates='memories')
    embedding_service = relationship('EmbeddingService', uselist=False)
    ai_service = relationship('AIService', uselist=False)
    agent_associations = relationship('AgentMemory', back_populates='memory',
                                      cascade='all, delete-orphan', passive_deletes=True)
    silos = relationship('Silo', back_populates='memory', passive_deletes='all')


class AgentMemory(Base):
    """Association table for Agent-Memory many-to-many relationship"""
    __tablename__ = 'agent_memories'
    __table_args__ = (
        CheckConstraint('recall_k IS NULL OR recall_k BETWEEN 1 AND 20', name='ck_agent_memory_recall_k'),
        CheckConstraint('write_every_n_turns IS NULL OR write_every_n_turns BETWEEN 1 AND 100',
                        name='ck_agent_memory_write_every_n_turns'),
        CheckConstraint("access IS NULL OR access IN ('read','write','read_write')",
                        name='ck_agent_memory_access'),
        CheckConstraint('idle_flush_hours IS NULL OR idle_flush_hours BETWEEN 0 AND 48',
                        name='ck_agent_memory_idle_flush_hours'),
        CheckConstraint('context_retention_days IS NULL OR context_retention_days BETWEEN 3 AND 365',
                        name='ck_agent_memory_context_retention_days'),
    )
    agent_id = Column(Integer, ForeignKey('Agent.agent_id', ondelete='CASCADE'), primary_key=True)
    memory_id = Column(Integer, ForeignKey('Memory.memory_id', ondelete='CASCADE'), primary_key=True, index=True)
    description = Column(Text, nullable=False)  # Optional override of the memory description ("" = use the memory's)
    # Optional per-agent overrides (NULL = inherit the memory's value)
    recall_k = Column(Integer, nullable=True)
    write_every_n_turns = Column(Integer, nullable=True)
    access = Column(String(10), nullable=True)  # read | write | read_write
    idle_flush_hours = Column(Integer, nullable=True)
    context_retention_days = Column(Integer, nullable=True)

    agent = relationship('Agent', foreign_keys=[agent_id], back_populates='memory_associations')
    memory = relationship('Memory', foreign_keys=[memory_id], back_populates='agent_associations')


class MemoryPendingTurn(Base):
    """Turn buffered for extraction: one row per (turn, active memory), deleted once processed, except the last 2 kept as context."""
    __tablename__ = 'memory_pending_turn'
    __table_args__ = (
        CheckConstraint('NOT (silo_user_id IS NOT NULL AND external_id IS NOT NULL)',
                        name='ck_memory_pending_turn_key_not_both'),
        Index('ix_memory_pending_turn_conv_mem', 'conversation_id', 'memory_id', 'id'),
        Index('ix_memory_pending_turn_silo_user', 'silo_user_id',
              postgresql_where=text('silo_user_id IS NOT NULL')),
    )

    id = Column(BigInteger, Identity(), primary_key=True)
    conversation_id = Column(Integer, ForeignKey('Conversation.conversation_id', ondelete='CASCADE'),
                             nullable=False)
    memory_id = Column(Integer, ForeignKey('Memory.memory_id', ondelete='CASCADE'), nullable=False)
    silo_user_id = Column(Integer, ForeignKey('User.user_id', ondelete='CASCADE'), nullable=True)
    external_id = Column(String(64), nullable=True)  # sha256 hex
    billing_user_id = Column(Integer, nullable=True)  # no FK
    user_text = Column(Text, nullable=False)
    assistant_text = Column(Text, nullable=True)  # NULL = paused for approval, not completed yet
    processed_at = Column(DateTime(timezone=True), nullable=True)  # set = already processed, kept only as extraction context
    create_date = Column(DateTime(timezone=True), server_default=text('now()'))
