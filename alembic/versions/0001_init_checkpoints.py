"""init agent checkpoints and approvals tables

Revision ID: 0001_init_checkpoints
Revises:
Create Date: 2026-12-14 15:20:00
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_init_checkpoints"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "agent_checkpoints",
        sa.Column("checkpoint_id", sa.String(length=64), nullable=False),
        sa.Column("parent_checkpoint_id", sa.String(length=64), nullable=True),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("graph_name", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False, server_default="default"),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("step_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("state_json", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("checkpoint_id"),
    )
    op.create_index("ix_agent_checkpoints_parent_checkpoint_id", "agent_checkpoints", ["parent_checkpoint_id"])
    op.create_index("ix_agent_checkpoints_session_id", "agent_checkpoints", ["session_id"])
    op.create_index("ix_agent_checkpoints_user_id", "agent_checkpoints", ["user_id"])
    op.create_index("ix_agent_checkpoints_status", "agent_checkpoints", ["status"])
    op.create_index("ix_agent_checkpoints_created_at", "agent_checkpoints", ["created_at"])

    op.create_table(
        "agent_approvals",
        sa.Column("approval_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=64), nullable=False),
        sa.Column("tool_call_id", sa.String(length=128), nullable=False),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("arguments_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("requested_by", sa.String(length=128), nullable=False),
        sa.Column("required_roles_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("reviewer_id", sa.String(length=128), nullable=True),
        sa.Column("review_comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["checkpoint_id"],
            ["agent_checkpoints.checkpoint_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("approval_id"),
    )
    op.create_index("ix_agent_approvals_session_id", "agent_approvals", ["session_id"])
    op.create_index("ix_agent_approvals_checkpoint_id", "agent_approvals", ["checkpoint_id"])
    op.create_index("ix_agent_approvals_status", "agent_approvals", ["status"])
    op.create_index("ix_agent_approvals_created_at", "agent_approvals", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_agent_approvals_created_at", table_name="agent_approvals")
    op.drop_index("ix_agent_approvals_status", table_name="agent_approvals")
    op.drop_index("ix_agent_approvals_checkpoint_id", table_name="agent_approvals")
    op.drop_index("ix_agent_approvals_session_id", table_name="agent_approvals")
    op.drop_table("agent_approvals")

    op.drop_index("ix_agent_checkpoints_created_at", table_name="agent_checkpoints")
    op.drop_index("ix_agent_checkpoints_status", table_name="agent_checkpoints")
    op.drop_index("ix_agent_checkpoints_user_id", table_name="agent_checkpoints")
    op.drop_index("ix_agent_checkpoints_session_id", table_name="agent_checkpoints")
    op.drop_index("ix_agent_checkpoints_parent_checkpoint_id", table_name="agent_checkpoints")
    op.drop_table("agent_checkpoints")
