"""用户长期记忆（结构化用户档案）契约、配额与存储端口。"""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.runtime import ClaimedRun, Principal
from agent_runtime.contracts.specs import Contract, Identifier, PositiveLimit

MemoryKind = Literal["constraint", "preference"]
MemorySourceKind = Literal["user_api", "confirmed_proposal"]
MemoryItemState = Literal["active", "deleted"]
MemoryProposalState = Literal["pending", "confirmed", "rejected", "expired"]


class UserMemoryProfile(Contract):
    """结构化用户档案画像；不放开自动长期画像、语义历史召回与复杂事实抽取。"""

    version: Literal["user-memory@1"] = "user-memory@1"
    memory_profile_ref: Literal["user-memory@1"] = "user-memory@1"
    automatic_long_term_profile: Literal[False] = False
    semantic_history_recall: Literal[False] = False
    complex_fact_extraction: Literal[False] = False
    max_constraints: PositiveLimit = 32
    max_constraint_chars: PositiveLimit = 200
    max_preferences: PositiveLimit = 32
    max_preference_chars: PositiveLimit = 200
    max_total_chars: PositiveLimit = 2500
    proposal_ttl_seconds: PositiveLimit = 900

    def max_items_for(self, kind: MemoryKind) -> int:
        return self.max_constraints if kind == "constraint" else self.max_preferences

    def max_chars_for(self, kind: MemoryKind) -> int:
        return self.max_constraint_chars if kind == "constraint" else self.max_preference_chars


def memory_content_hash(
    *,
    tenant_id: str,
    subject_id: str,
    application_id: str,
    kind: MemoryKind,
    item_key: str | None,
    text: str,
    source_kind: MemorySourceKind,
    source_ref: dict[str, JsonValue] | None = None,
) -> str:
    """计算档案条目规范内容哈希，覆盖范围、种类、键、正文与来源。"""
    return canonical_hash(
        {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "application_id": application_id,
            "kind": kind,
            "item_key": item_key,
            "text": text,
            "source_kind": source_kind,
            "source_ref": source_ref or {},
        }
    )


def snapshot_content_hash(
    constraints: tuple[UserMemorySnapshotEntry, ...],
    preferences: tuple[UserMemorySnapshotEntry, ...],
) -> str:
    """计算 run 内冻结用户档案快照的规范哈希。"""
    return canonical_hash(
        {
            "constraints": [entry.model_dump(mode="json") for entry in constraints],
            "preferences": [entry.model_dump(mode="json") for entry in preferences],
        }
    )


class UserMemoryItem(Contract):
    memory_id: Identifier
    kind: MemoryKind
    item_key: Identifier | None = None
    text: str | None = Field(default=None, min_length=1, max_length=200)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_kind: MemorySourceKind
    source_ref: dict[str, JsonValue] = Field(default_factory=dict)
    revision: int = Field(ge=1, strict=True)
    state: MemoryItemState
    created_at: AwareDatetime
    updated_at: AwareDatetime
    deleted_at: AwareDatetime | None = None
    purged_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.state == "active":
            if self.text is None or not self.text.strip():
                raise ValueError("活跃档案条目必须包含非空正文")
            if self.deleted_at is not None or self.purged_at is not None:
                raise ValueError("活跃档案条目不能携带删除或清理时间戳")
        else:
            if self.text is not None or self.deleted_at is None or self.purged_at is None:
                raise ValueError("已删除档案条目必须置空正文并记录删除与清理时间")
        return self


class UserMemoryProposal(Contract):
    proposal_id: Identifier
    run_id: Identifier
    session_id: Identifier
    operation_id: Identifier
    logical_call_id: Identifier
    kind: MemoryKind
    item_key: Identifier | None = None
    text: str | None = Field(default=None, min_length=1, max_length=200)
    state: MemoryProposalState
    expires_at: AwareDatetime
    memory_id: Identifier | None = None
    created_at: AwareDatetime
    decided_at: AwareDatetime | None = None
    purged_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.state == "confirmed" and self.memory_id is None:
            raise ValueError("已确认提议必须绑定 memory_id")
        if self.state != "confirmed" and self.memory_id is not None:
            raise ValueError("非确认状态提议不得绑定 memory_id")
        if self.state in {"rejected", "expired"} and self.text is not None:
            raise ValueError("已拒绝或过期提议必须置空正文")
        return self


class UserMemorySnapshotEntry(Contract):
    memory_id: Identifier
    text: str = Field(min_length=1, max_length=200)


class UserMemorySnapshot(Contract):
    run_id: Identifier
    constraints: tuple[UserMemorySnapshotEntry, ...] = ()
    preferences: tuple[UserMemorySnapshotEntry, ...] = ()
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    captured_at: AwareDatetime
    purged_at: AwareDatetime | None = None

    @property
    def is_empty(self) -> bool:
        return self.purged_at is not None or (not self.constraints and not self.preferences)

    def to_context_payload(self) -> dict[str, JsonValue]:
        return {
            "kind": "user_memory",
            "content_hash": self.content_hash,
            "constraints": [entry.model_dump(mode="json") for entry in self.constraints],
            "preferences": [entry.model_dump(mode="json") for entry in self.preferences],
        }


class CreateUserMemoryRequest(Contract):
    kind: MemoryKind
    text: str = Field(min_length=1, max_length=4000)
    item_key: Identifier | None = None
    idempotency_key: Identifier

    @model_validator(mode="after")
    def validate_text(self) -> Self:
        if not self.text.strip():
            raise ValueError("档案正文不能为空白字符")
        return self


class UpdateUserMemoryRequest(Contract):
    expected_revision: int = Field(ge=1, strict=True)
    text: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def validate_text(self) -> Self:
        if not self.text.strip():
            raise ValueError("档案正文不能为空白字符")
        return self


class DeleteUserMemoryRequest(Contract):
    expected_revision: int = Field(ge=1, strict=True)


class ConfirmMemoryProposalRequest(Contract):
    idempotency_key: Identifier


class UserMemoryStore(Protocol):
    async def require_schema(self) -> None: ...

    async def list_active(
        self, principal: Principal, kind: MemoryKind | None = None
    ) -> tuple[UserMemoryItem, ...]: ...

    async def create(
        self, principal: Principal, request: CreateUserMemoryRequest
    ) -> UserMemoryItem: ...

    async def update(
        self, principal: Principal, memory_id: str, request: UpdateUserMemoryRequest
    ) -> UserMemoryItem: ...

    async def delete(
        self, principal: Principal, memory_id: str, request: DeleteUserMemoryRequest
    ) -> UserMemoryItem: ...

    async def list_proposals(
        self,
        principal: Principal,
        *,
        state: MemoryProposalState | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[UserMemoryProposal, ...]: ...

    async def stage_proposal(
        self,
        run: ClaimedRun,
        owner: str,
        operation_id: str,
        logical_call_id: str,
        kind: MemoryKind,
        text: str,
        item_key: str | None = None,
    ) -> UserMemoryProposal: ...

    async def confirm(
        self, principal: Principal, proposal_id: str, request: ConfirmMemoryProposalRequest
    ) -> tuple[UserMemoryProposal, UserMemoryItem]: ...

    async def reject(self, principal: Principal, proposal_id: str) -> UserMemoryProposal: ...

    async def capture_snapshot(self, run: ClaimedRun, owner: str) -> UserMemorySnapshot: ...
