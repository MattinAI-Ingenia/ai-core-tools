"""Shared agent memory: Memory, agent_memories, memory_pending_turn,
Silo memory key columns + constraints + partial unique indexes,
Agent.memory_enabled, Conversation.memory_excluded.

Revision ID: agmem001
Revises: ichat004

Upgrade: legacy free-text Silo.silo_type='MEMORY' rows are rewritten to 'CUSTOM'
(the new type-consistency CHECK ties 'MEMORY' to Silo.memory_id).

Downgrade: refuses (RuntimeError, nothing changed) if any memory silo lives in
Qdrant; otherwise deletes the PGVector collections (silo_{id}) of the memory
silos, then the memory silos themselves and every memory table/column.

Operational notes: the MEMORY -> CUSTOM rewrite is one-way (the downgrade does
not restore it); the downgrade purge cost is proportional to the PGVector data
of the memory silos; to roll back, downgrade first, then deploy the old image.
lock_timeout comes from alembic/env.py (ALEMBIC_LOCK_TIMEOUT).
"""

from alembic import op
import sqlalchemy as sa

revision = "agmem001"
down_revision = "ichat004"
branch_labels = None
depends_on = None


def _table_exists(bind, name: str) -> bool:
    return bind.execute(sa.text("SELECT to_regclass(:n)"), {"n": name}).scalar() is not None


def upgrade():
    op.create_table(
        "Memory",
        sa.Column("memory_id", sa.Integer(), primary_key=True),
        sa.Column("app_id", sa.Integer(), sa.ForeignKey("App.app_id"), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("scope", sa.String(10), nullable=False),
        sa.Column("vector_db_type", sa.String(45), nullable=False, server_default="PGVECTOR"),
        sa.Column("embedding_service_id", sa.Integer(),
                  sa.ForeignKey("embedding_service.service_id"), nullable=False),
        sa.Column("ai_service_id", sa.Integer(),
                  sa.ForeignKey("AIService.service_id", ondelete="SET NULL"), nullable=True),
        sa.Column("extraction_prompt", sa.Text(), nullable=False),
        sa.Column("write_every_n_turns", sa.Integer(), nullable=False, server_default=sa.text("5")),
        sa.Column("recall_k", sa.Integer(), nullable=False, server_default=sa.text("5")),
        sa.Column("create_date", sa.DateTime()),
        sa.Column("update_date", sa.DateTime()),
        sa.CheckConstraint("write_every_n_turns BETWEEN 1 AND 100", name="ck_memory_write_every_n_turns"),
        sa.CheckConstraint("recall_k BETWEEN 1 AND 20", name="ck_memory_recall_k"),
        sa.CheckConstraint("scope IN ('user','open')", name="ck_memory_scope"),
    )
    op.create_index("uq_memory_app_lower_name", "Memory",
                    ["app_id", sa.text("lower(name)")], unique=True)
    op.create_index("ix_Memory_app_id", "Memory", ["app_id"])
    op.create_index("ix_Memory_embedding_service_id", "Memory", ["embedding_service_id"])
    op.create_index("ix_Memory_ai_service_id", "Memory", ["ai_service_id"])

    op.create_table(
        "agent_memories",
        sa.Column("agent_id", sa.Integer(), sa.ForeignKey("Agent.agent_id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("memory_id", sa.Integer(), sa.ForeignKey("Memory.memory_id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("description", sa.Text(), nullable=False),
    )
    op.create_index("ix_agent_memories_memory_id", "agent_memories", ["memory_id"])

    op.create_table(
        "memory_pending_turn",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("conversation_id", sa.Integer(),
                  sa.ForeignKey("Conversation.conversation_id", ondelete="CASCADE"), nullable=False),
        sa.Column("memory_id", sa.Integer(),
                  sa.ForeignKey("Memory.memory_id", ondelete="CASCADE"), nullable=False),
        sa.Column("silo_user_id", sa.Integer(),
                  sa.ForeignKey("User.user_id", ondelete="CASCADE"), nullable=True),
        sa.Column("external_id", sa.String(64), nullable=True),
        sa.Column("billing_user_id", sa.Integer(), nullable=True),
        sa.Column("user_text", sa.Text(), nullable=False),
        sa.Column("assistant_text", sa.Text(), nullable=True),
        sa.Column("create_date", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.CheckConstraint("NOT (silo_user_id IS NOT NULL AND external_id IS NOT NULL)",
                           name="ck_memory_pending_turn_key_not_both"),
    )
    op.create_index("ix_memory_pending_turn_conv_mem", "memory_pending_turn",
                    ["conversation_id", "memory_id", "id"])
    op.create_index("ix_memory_pending_turn_silo_user", "memory_pending_turn", ["silo_user_id"],
                    postgresql_where=sa.text("silo_user_id IS NOT NULL"))

    # Silo (FKs are NO ACTION on purpose: MemorySiloService is the only deletion path)
    op.add_column("Silo", sa.Column("memory_id", sa.Integer(), sa.ForeignKey("Memory.memory_id"), nullable=True))
    op.add_column("Silo", sa.Column("user_id", sa.Integer(), sa.ForeignKey("User.user_id"), nullable=True))
    op.add_column("Silo", sa.Column("external_id", sa.String(64), nullable=True))
    # Legacy free-text silo_type='MEMORY' rows would violate the type-consistency CHECK.
    op.execute("UPDATE \"Silo\" SET silo_type='CUSTOM' WHERE silo_type='MEMORY'")
    op.create_check_constraint("ck_silo_memory_user_not_both_external", "Silo",
                               "NOT (user_id IS NOT NULL AND external_id IS NOT NULL)")
    op.create_check_constraint("ck_silo_memory_type_consistency", "Silo",
                               "(COALESCE(silo_type, '') = 'MEMORY') = (memory_id IS NOT NULL)")
    op.create_check_constraint("ck_silo_memory_keys_require_memory", "Silo",
                               "memory_id IS NOT NULL OR (user_id IS NULL AND external_id IS NULL)")
    op.create_index("uq_silo_memory_user", "Silo", ["memory_id", "user_id"], unique=True,
                    postgresql_where=sa.text("user_id IS NOT NULL"))
    op.create_index("uq_silo_memory_external", "Silo", ["memory_id", "external_id"], unique=True,
                    postgresql_where=sa.text("external_id IS NOT NULL"))
    op.create_index("uq_silo_memory_open", "Silo", ["memory_id"], unique=True,
                    postgresql_where=sa.text("memory_id IS NOT NULL AND user_id IS NULL AND external_id IS NULL"))
    op.create_index("ix_silo_memory_id", "Silo", ["memory_id"],
                    postgresql_where=sa.text("memory_id IS NOT NULL"))
    op.create_index("ix_silo_user_id", "Silo", ["user_id"],
                    postgresql_where=sa.text("user_id IS NOT NULL"))

    op.add_column("Agent", sa.Column("memory_enabled", sa.Boolean(), nullable=False,
                                     server_default=sa.text("true")))
    op.add_column("Conversation", sa.Column("memory_excluded", sa.Boolean(), nullable=False,
                                            server_default=sa.text("false")))


def downgrade():
    bind = op.get_bind()

    # Refuse before touching anything: Qdrant collections cannot be dropped from here.
    qdrant = bind.execute(sa.text(
        'SELECT silo_id FROM "Silo" WHERE memory_id IS NOT NULL '
        "AND upper(coalesce(vector_db_type, '')) = 'QDRANT' ORDER BY silo_id")).fetchall()
    if qdrant:
        raise RuntimeError(
            "agmem001 downgrade refused: the memory silos "
            f"{[r[0] for r in qdrant]} are stored in Qdrant. Delete those memories (or their "
            "collections silo_<id>) first, then run the downgrade again."
        )

    silo_ids = [r[0] for r in bind.execute(sa.text(
        'SELECT silo_id FROM "Silo" WHERE memory_id IS NOT NULL ORDER BY silo_id'))]
    if silo_ids and _table_exists(bind, "langchain_pg_collection") and _table_exists(bind, "langchain_pg_embedding"):
        names = [f"silo_{i}" for i in silo_ids]
        bind.execute(
            sa.text(
                "DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                "(SELECT uuid FROM langchain_pg_collection WHERE name = ANY(:n))"
            ),
            {"n": names},
        )
        bind.execute(sa.text("DELETE FROM langchain_pg_collection WHERE name = ANY(:n)"), {"n": names})

    op.drop_column("Conversation", "memory_excluded")
    op.drop_column("Agent", "memory_enabled")

    op.execute('UPDATE "Agent" SET silo_id = NULL WHERE silo_id IN (SELECT silo_id FROM "Silo" WHERE memory_id IS NOT NULL)')
    op.execute('DELETE FROM "Silo" WHERE memory_id IS NOT NULL')
    op.drop_index("ix_silo_memory_id", table_name="Silo")
    op.drop_index("ix_silo_user_id", table_name="Silo")
    op.drop_index("uq_silo_memory_open", table_name="Silo")
    op.drop_index("uq_silo_memory_external", table_name="Silo")
    op.drop_index("uq_silo_memory_user", table_name="Silo")
    op.drop_constraint("ck_silo_memory_keys_require_memory", "Silo", type_="check")
    op.drop_constraint("ck_silo_memory_type_consistency", "Silo", type_="check")
    op.drop_constraint("ck_silo_memory_user_not_both_external", "Silo", type_="check")
    op.drop_column("Silo", "external_id")
    op.drop_column("Silo", "user_id")
    op.drop_column("Silo", "memory_id")

    op.drop_index("ix_memory_pending_turn_silo_user", table_name="memory_pending_turn")
    op.drop_index("ix_memory_pending_turn_conv_mem", table_name="memory_pending_turn")
    op.drop_table("memory_pending_turn")
    op.drop_index("ix_agent_memories_memory_id", table_name="agent_memories")
    op.drop_table("agent_memories")
    op.drop_index("ix_Memory_ai_service_id", table_name="Memory")
    op.drop_index("ix_Memory_embedding_service_id", table_name="Memory")
    op.drop_index("ix_Memory_app_id", table_name="Memory")
    op.drop_index("uq_memory_app_lower_name", table_name="Memory")
    op.drop_table("Memory")
