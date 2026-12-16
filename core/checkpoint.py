from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    delete,
    desc,
    event,
    select,
    update,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from core.context import AgentState, PendingApproval, RuntimeContext

if TYPE_CHECKING:
    from config.settings import Settings


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_checkpoint_id() -> str:
    return f"ckpt_{uuid.uuid4().hex[:14]}"


# ============================================================================
# SQLAlchemy 2.0 ORM 模型（同时作为 Alembic 迁移的 target_metadata）
# ============================================================================
class Base(DeclarativeBase):
    """全局 ORM 声明基类（供 core/checkpoint.py 与 alembic/env.py 共享）。"""


class CheckpointORM(Base):
    __tablename__ = "agent_checkpoints"

    checkpoint_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parent_checkpoint_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    graph_name: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    step_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    state_json: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        index=True,
    )


class ApprovalORM(Base):
    __tablename__ = "agent_approvals"

    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    checkpoint_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("agent_checkpoints.checkpoint_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_call_id: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    arguments_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    requested_by: Mapped[str] = mapped_column(String(128), nullable=False)
    required_roles_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    reviewer_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    review_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        index=True,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ============================================================================
# 领域契约 DTO
# ============================================================================
class CheckpointRecord(BaseModel):
    checkpoint_id: str
    parent_checkpoint_id: str | None = None
    session_id: str
    graph_name: str
    user_id: str
    tenant_id: str = "default"
    status: str
    step_count: int = 0
    state: AgentState
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)


class ApprovalRecord(BaseModel):
    approval_id: str
    session_id: str
    checkpoint_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    requested_by: str
    required_roles: list[str] = Field(default_factory=list)
    status: Literal["pending", "approved", "rejected", "expired"] = "pending"
    reviewer_id: str | None = None
    review_comment: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    resolved_at: datetime | None = None


# ============================================================================
# Checkpoint 存储抽象与实现
# ============================================================================
class BaseCheckpointStore(ABC):
    """会话状态与人工审批记录持久化抽象接口。"""

    @abstractmethod
    async def initialize(self, *, auto_create_tables: bool = False) -> None:
        """初始化存储连接。"""

    @abstractmethod
    async def close(self) -> None:
        """关闭连接池与底层资源。"""

    @abstractmethod
    async def save_checkpoint(
        self,
        session_id: str,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        graph_name: str,
        status: str,
        parent_checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        """保存一条不可变 Checkpoint 快照并更新 state.last_checkpoint_id。"""

    @abstractmethod
    async def get_latest_checkpoint(self, session_id: str) -> CheckpointRecord | None:
        """获取指定会话最新一条 Checkpoint。"""

    @abstractmethod
    async def list_checkpoints(self, session_id: str, limit: int = 20) -> list[CheckpointRecord]:
        """按时间倒序列出会话历史 Checkpoint。"""

    @abstractmethod
    async def delete_session(self, session_id: str) -> int:
        """删除指定会话的全部 Checkpoint 及关联审批记录，返回删除数量。"""

    @abstractmethod
    async def save_approval(
        self,
        approval: PendingApproval,
        checkpoint_id: str,
    ) -> ApprovalRecord:
        """持久化一条待人工审批记录。"""

    @abstractmethod
    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        """按 approval_id 查询审批记录。"""

    @abstractmethod
    async def get_pending_approval(self, session_id: str) -> ApprovalRecord | None:
        """查询会话当前处于 pending 状态的最新审批记录。"""

    @abstractmethod
    async def resolve_approval(
        self,
        approval_id: str,
        *,
        status: Literal["approved", "rejected"],
        reviewer_id: str,
        comment: str | None = None,
    ) -> ApprovalRecord | None:
        """仅原子转换 pending 审批，未命中返回 None。审批决定不代表工具执行结果。"""


class MemoryCheckpointStore(BaseCheckpointStore):
    """纯内存 Checkpoint 存储（零 I/O，适合单测与临时 CLI 会话）。"""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._checkpoints: dict[str, list[CheckpointRecord]] = {}
        self._approvals: dict[str, ApprovalRecord] = {}

    async def initialize(self, *, auto_create_tables: bool = False) -> None:
        return None

    async def close(self) -> None:
        return None

    async def save_checkpoint(
        self,
        session_id: str,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        graph_name: str,
        status: str,
        parent_checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        ckpt_id = _new_checkpoint_id()
        parent_id = parent_checkpoint_id or state.last_checkpoint_id
        state.last_checkpoint_id = ckpt_id

        # 深拷贝防止后续内存状态变异污染已归档快照
        state_copy = AgentState.model_validate_json(state.model_dump_json())
        record = CheckpointRecord(
            checkpoint_id=ckpt_id,
            parent_checkpoint_id=parent_id,
            session_id=session_id,
            graph_name=graph_name,
            user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            status=status,
            step_count=state.step_count,
            state=state_copy,
            metadata=dict(metadata or {}),
        )
        async with self._lock:
            self._checkpoints.setdefault(session_id, []).append(record)
        return record

    async def get_latest_checkpoint(self, session_id: str) -> CheckpointRecord | None:
        async with self._lock:
            items = self._checkpoints.get(session_id)
            if not items:
                return None
            latest = items[-1]
            return latest.model_copy(
                update={"state": AgentState.model_validate_json(latest.state.model_dump_json())}
            )

    async def list_checkpoints(self, session_id: str, limit: int = 20) -> list[CheckpointRecord]:
        async with self._lock:
            items = self._checkpoints.get(session_id, [])
            return list(reversed(items))[:limit]

    async def delete_session(self, session_id: str) -> int:
        async with self._lock:
            removed = len(self._checkpoints.pop(session_id, []))
            stale_ids = [
                aid for aid, rec in self._approvals.items() if rec.session_id == session_id
            ]
            for aid in stale_ids:
                self._approvals.pop(aid, None)
            return removed

    async def save_approval(
        self,
        approval: PendingApproval,
        checkpoint_id: str,
    ) -> ApprovalRecord:
        record = ApprovalRecord(
            approval_id=approval.approval_id,
            session_id=approval.session_id,
            checkpoint_id=checkpoint_id,
            tool_call_id=approval.tool_call_id,
            tool_name=approval.tool_name,
            arguments=dict(approval.arguments),
            requested_by=approval.requested_by,
            required_roles=list(approval.required_roles),
            status="pending",
        )
        async with self._lock:
            self._approvals[record.approval_id] = record
        return record

    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        async with self._lock:
            rec = self._approvals.get(approval_id)
            return rec.model_copy(deep=True) if rec else None

    async def get_pending_approval(self, session_id: str) -> ApprovalRecord | None:
        async with self._lock:
            matches = [
                rec
                for rec in self._approvals.values()
                if rec.session_id == session_id and rec.status == "pending"
            ]
            if not matches:
                return None
            matches.sort(key=lambda r: r.created_at, reverse=True)
            return matches[0].model_copy(deep=True)

    async def resolve_approval(
        self,
        approval_id: str,
        *,
        status: Literal["approved", "rejected"],
        reviewer_id: str,
        comment: str | None = None,
    ) -> ApprovalRecord | None:
        async with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is None or rec.status != "pending":
                return None
            updated = rec.model_copy(
                update={
                    "status": status,
                    "reviewer_id": reviewer_id,
                    "review_comment": comment,
                    "resolved_at": _utc_now(),
                }
            )
            self._approvals[approval_id] = updated
            return updated.model_copy(deep=True)


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """若使用本地 SQLite 文件，自动确保其父目录存在。"""
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if database_url.startswith(prefix):
            raw_path = database_url[len(prefix) :]
            if raw_path and raw_path != ":memory:" and not raw_path.startswith("file:"):
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
            return


class SQLAlchemyCheckpointStore(BaseCheckpointStore):
    """基于异步 SQLAlchemy 2.0 的持久化 Checkpoint 存储（兼容 SQLite 与 PostgreSQL）。"""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        _ensure_sqlite_parent_dir(database_url)
        self.database_url = database_url
        self._engine: AsyncEngine = create_async_engine(database_url, echo=echo)
        if database_url.startswith("sqlite"):
            @event.listens_for(self._engine.sync_engine, "connect")
            def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine,
            expire_on_commit=False,
        )
        self._last_ts: datetime | None = None

    def _next_utc_now(self) -> datetime:
        """保证同一进程内连续写入的 Checkpoint 时间戳严格单调递增，避免同微秒排序抖动。"""
        now = _utc_now()
        if self._last_ts is not None and now <= self._last_ts:
            now = self._last_ts + timedelta(microseconds=1)
        self._last_ts = now
        return now

    async def initialize(self, *, auto_create_tables: bool = False) -> None:
        if auto_create_tables or ":memory:" in self.database_url:
            async with self._engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        else:
            # 生产模式下依赖 Alembic 管理表结构，此处仅校验连通性
            async with self._engine.connect() as conn:
                await conn.exec_driver_sql("SELECT 1")

    async def close(self) -> None:
        await self._engine.dispose()

    @staticmethod
    def _orm_to_checkpoint(row: CheckpointORM) -> CheckpointRecord:
        return CheckpointRecord(
            checkpoint_id=row.checkpoint_id,
            parent_checkpoint_id=row.parent_checkpoint_id,
            session_id=row.session_id,
            graph_name=row.graph_name,
            user_id=row.user_id,
            tenant_id=row.tenant_id,
            status=row.status,
            step_count=row.step_count,
            state=AgentState.model_validate_json(row.state_json),
            metadata=json.loads(row.metadata_json) if row.metadata_json else {},
            created_at=row.created_at,
        )

    @staticmethod
    def _orm_to_approval(row: ApprovalORM) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=row.approval_id,
            session_id=row.session_id,
            checkpoint_id=row.checkpoint_id,
            tool_call_id=row.tool_call_id,
            tool_name=row.tool_name,
            arguments=json.loads(row.arguments_json) if row.arguments_json else {},
            requested_by=row.requested_by,
            required_roles=json.loads(row.required_roles_json) if row.required_roles_json else [],
            status=row.status,  # type: ignore[arg-type]
            reviewer_id=row.reviewer_id,
            review_comment=row.review_comment,
            created_at=row.created_at,
            resolved_at=row.resolved_at,
        )

    async def save_checkpoint(
        self,
        session_id: str,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        graph_name: str,
        status: str,
        parent_checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        ckpt_id = _new_checkpoint_id()
        parent_id = parent_checkpoint_id or state.last_checkpoint_id
        state.last_checkpoint_id = ckpt_id
        now = self._next_utc_now()

        orm = CheckpointORM(
            checkpoint_id=ckpt_id,
            parent_checkpoint_id=parent_id,
            session_id=session_id,
            graph_name=graph_name,
            user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            status=status,
            step_count=state.step_count,
            state_json=state.model_dump_json(),
            metadata_json=json.dumps(metadata or {}, ensure_ascii=False, default=str),
            created_at=now,
        )
        async with self._session_factory() as db:
            db.add(orm)
            await db.commit()
        return self._orm_to_checkpoint(orm)

    async def get_latest_checkpoint(self, session_id: str) -> CheckpointRecord | None:
        stmt = (
            select(CheckpointORM)
            .where(CheckpointORM.session_id == session_id)
            .order_by(desc(CheckpointORM.created_at))
            .limit(1)
        )
        async with self._session_factory() as db:
            row = (await db.execute(stmt)).scalar_one_or_none()
            return self._orm_to_checkpoint(row) if row else None

    async def list_checkpoints(self, session_id: str, limit: int = 20) -> list[CheckpointRecord]:
        stmt = (
            select(CheckpointORM)
            .where(CheckpointORM.session_id == session_id)
            .order_by(desc(CheckpointORM.created_at))
            .limit(limit)
        )
        async with self._session_factory() as db:
            rows = (await db.execute(stmt)).scalars().all()
            return [self._orm_to_checkpoint(r) for r in rows]

    async def delete_session(self, session_id: str) -> int:
        async with self._session_factory() as db:
            await db.execute(delete(ApprovalORM).where(ApprovalORM.session_id == session_id))
            res = await db.execute(
                delete(CheckpointORM).where(CheckpointORM.session_id == session_id)
            )
            await db.commit()
            return int(res.rowcount or 0)

    async def save_approval(
        self,
        approval: PendingApproval,
        checkpoint_id: str,
    ) -> ApprovalRecord:
        orm = ApprovalORM(
            approval_id=approval.approval_id,
            session_id=approval.session_id,
            checkpoint_id=checkpoint_id,
            tool_call_id=approval.tool_call_id,
            tool_name=approval.tool_name,
            arguments_json=json.dumps(approval.arguments, ensure_ascii=False, default=str),
            requested_by=approval.requested_by,
            required_roles_json=json.dumps(approval.required_roles, ensure_ascii=False),
            status="pending",
            created_at=_utc_now(),
        )
        async with self._session_factory() as db:
            db.add(orm)
            await db.commit()
        return self._orm_to_approval(orm)

    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        async with self._session_factory() as db:
            row = await db.get(ApprovalORM, approval_id)
            return self._orm_to_approval(row) if row else None

    async def get_pending_approval(self, session_id: str) -> ApprovalRecord | None:
        stmt = (
            select(ApprovalORM)
            .where(ApprovalORM.session_id == session_id, ApprovalORM.status == "pending")
            .order_by(desc(ApprovalORM.created_at))
            .limit(1)
        )
        async with self._session_factory() as db:
            row = (await db.execute(stmt)).scalar_one_or_none()
            return self._orm_to_approval(row) if row else None

    async def resolve_approval(
        self,
        approval_id: str,
        *,
        status: Literal["approved", "rejected"],
        reviewer_id: str,
        comment: str | None = None,
    ) -> ApprovalRecord | None:
        async with self._session_factory() as db:
            result = await db.execute(
                update(ApprovalORM)
                .where(ApprovalORM.approval_id == approval_id, ApprovalORM.status == "pending")
                .values(
                    status=status,
                    reviewer_id=reviewer_id,
                    review_comment=comment,
                    resolved_at=_utc_now(),
                )
            )
            if result.rowcount != 1:
                return None
            row = await db.get(ApprovalORM, approval_id)
            if row is None:
                return None
            await db.commit()
            return self._orm_to_approval(row)


def create_checkpoint_store(settings: Settings) -> BaseCheckpointStore:
    if settings.checkpoint_backend == "memory":
        return MemoryCheckpointStore()
    return SQLAlchemyCheckpointStore(settings.resolved_database_url)
