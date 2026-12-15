from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EventType(StrEnum):
    """引擎统一流式事件类型（同时服务 CLI 终端与 FastAPI SSE 接口）。"""

    RUN_START = "run_start"
    NODE_START = "node_start"
    NODE_END = "node_end"
    THINKING = "thinking"
    TEXT_DELTA = "text_delta"
    TEXT_DONE = "text_done"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    PERMISSION_DENIED = "permission_denied"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_RESOLVED = "approval_resolved"
    RUN_PAUSED = "run_paused"
    MAX_STEPS_FALLBACK = "max_steps_fallback"
    ERROR = "error"
    RUN_END = "run_end"


class AgentEvent(BaseModel):
    """统一 SSE / 内部事件契约。"""

    type: EventType
    data: dict[str, Any] = Field(default_factory=dict)
    trace_id: str = ""
    session_id: str = ""
    node: str | None = None
    timestamp: float = Field(default_factory=time.time)

    def to_sse(self) -> str:
        """序列化为标准 Server-Sent Events 帧。"""
        return f"event: {self.type.value}\ndata: {self.model_dump_json()}\n\n"
