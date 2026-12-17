from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:10]}"


def _new_trace_id() -> str:
    return f"tr_{uuid.uuid4().hex[:12]}"


def _new_approval_id() -> str:
    return f"appr_{uuid.uuid4().hex[:12]}"


class RuntimeContext(BaseModel):
    """可信运行时身份与追踪上下文（只读，绝不暴露给 LLM，绝不允许工具入参覆盖）。"""

    model_config = ConfigDict(frozen=True)

    user_id: str = "local_guest"
    roles: tuple[str, ...] = ("guest",)
    tenant_id: str = "default"
    session_id: str = Field(default_factory=_new_session_id)
    trace_id: str = Field(default_factory=_new_trace_id)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("roles", mode="before")
    @classmethod
    def _normalize_roles(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ("guest",)
        raw_items = value.split(",") if isinstance(value, str) else list(value)
        seen: list[str] = []
        for item in raw_items:
            normalized = str(item).strip().lower()
            if normalized and normalized not in seen:
                seen.append(normalized)
        return tuple(seen) if seen else ("guest",)

    def has_role(self, role: str) -> bool:
        return role.strip().lower() in self.roles

    def has_any_role(self, required_roles: Sequence[str]) -> bool:
        """显式最小权限校验：工具未声明 roles（或含 '*'）视为公开；否则需至少命中其一。"""
        if not required_roles:
            return True
        normalized_required = {r.strip().lower() for r in required_roles if r.strip()}
        if not normalized_required or "*" in normalized_required:
            return True
        return any(role in normalized_required for role in self.roles)

    def with_identity(self, user_id: str, roles: Sequence[str]) -> RuntimeContext:
        """切换当前用户身份与角色（保留 session_id / tenant_id，刷新 trace_id）。"""
        return self.model_copy(
            update={
                "user_id": user_id,
                "roles": self._normalize_roles(roles),
                "trace_id": _new_trace_id(),
            }
        )

    def with_new_trace(self) -> RuntimeContext:
        return self.model_copy(update={"trace_id": _new_trace_id()})

    def with_new_session(self) -> RuntimeContext:
        return self.model_copy(
            update={
                "session_id": _new_session_id(),
                "trace_id": _new_trace_id(),
            }
        )


class PendingApproval(BaseModel):
    """高危工具触发人工审批中断时持久化的挂起快照。"""

    approval_id: str = Field(default_factory=_new_approval_id)
    session_id: str = ""
    trace_id: str = ""
    node: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    requested_by: str
    requested_roles: list[str] = Field(default_factory=list)
    required_roles: list[str] = Field(default_factory=list)
    # 旧快照缺少批次授权时禁止重放，显式 None 表示原批次未额外限制。
    allowed_tools: tuple[str, ...] | None = ()
    remaining_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class PausedState(BaseModel):
    """用户主动暂停或客户端断流时持久化的断点上下文，用于无损续跑。"""

    node: str
    reason: str = "user_cancelled"
    partial_text: str = ""
    # 旧快照缺少批次授权时禁止重放，显式 None 表示原批次未额外限制。
    allowed_tools: tuple[str, ...] | None = ()
    remaining_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    step_count: int = 0
    paused_at: float = Field(default_factory=time.time)


class AgentState(BaseModel):
    """图编排执行状态、多轮对话消息历史与中断挂起上下文。"""

    messages: list[dict[str, Any]] = Field(default_factory=list)
    current_node: str | None = None
    step_count: int = 0
    total_turns: int = 0
    final_answer: str = ""
    terminated_reason: str | None = None
    pending_approval: PendingApproval | None = None
    paused_state: PausedState | None = None
    last_checkpoint_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    def start_turn(self) -> None:
        self.step_count = 0
        self.current_node = None
        self.final_answer = ""
        self.terminated_reason = None
        self.paused_state = None
        self.total_turns += 1
        self.data.pop("needs_continue", None)
        self.data.pop("resume_mode", None)
        self.data.pop("resume_partial_text", None)

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(
        self,
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)

    def add_tool_message(self, tool_call_id: str, name: str, content: str) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }
        )

    def reset(self) -> None:
        self.messages.clear()
        self.current_node = None
        self.step_count = 0
        self.total_turns = 0
        self.final_answer = ""
        self.terminated_reason = None
        self.pending_approval = None
        self.paused_state = None
        self.last_checkpoint_id = None
        self.data.clear()

    def summary(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "step_count": self.step_count,
            "current_node": self.current_node,
            "terminated_reason": self.terminated_reason,
            "message_count": len(self.messages),
            "last_checkpoint_id": self.last_checkpoint_id,
            "has_pending_approval": self.pending_approval is not None,
            "pending_approval_id": (
                self.pending_approval.approval_id if self.pending_approval else None
            ),
            "is_paused": self.paused_state is not None,
            "paused_node": self.paused_state.node if self.paused_state else None,
            "paused_partial_text": self.paused_state.partial_text if self.paused_state else "",
            "paused_remaining_tool_calls": (
                len(self.paused_state.remaining_tool_calls) if self.paused_state else 0
            ),
            "data": dict(self.data),
        }
