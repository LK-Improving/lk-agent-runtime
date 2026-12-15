from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from core.context import AgentState, PausedState
from server.dependencies import ContainerDep, RuntimeContextDep, ServiceContainer

router = APIRouter(prefix="/api/v1", tags=["chat"])

_DATA_URI_B64_RE = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,", re.IGNORECASE)
_FORBIDDEN_B64_KEYS = frozenset(
    {"base64", "image_base64", "b64", "b64_json", "data_url", "raw_bytes", "content_base64"}
)


def _contains_inline_base64(value: Any) -> bool:
    if isinstance(value, str):
        return bool(_DATA_URI_B64_RE.search(value))
    if isinstance(value, dict):
        return any(
            str(k).strip().lower() in _FORBIDDEN_B64_KEYS or _contains_inline_base64(v)
            for k, v in value.items()
        )
    if isinstance(value, list):
        return any(_contains_inline_base64(item) for item in value)
    return False


class ChatRequest(BaseModel):
    """SSE / 同步对话请求体（支持普通对话及 paused 态无损续跑）。"""

    message: str | None = Field(
        default=None,
        description="用户输入消息；当 resume_paused=true 直接续跑时可省略或为空字符串",
    )
    session_id: str | None = Field(
        default=None,
        description="会话 ID（同会话自动恢复历史 Checkpoint，并受同会话并发锁保护）",
    )
    resume_paused: bool = Field(
        default=False,
        description="是否从 paused 状态无损续跑（true 时支持不传 message 直接继续，或传入补充要求微调后继续）",
    )
    attachments: list[dict[str, Any]] | None = Field(
        default=None,
        description="可选附件引用列表（仅接受 AttachmentRef，严禁传入 Base64 / data:URI）",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="可选覆盖本轮最大执行步数（用于触发或放宽熔断上限）",
    )

    @model_validator(mode="after")
    def _validate_message_or_resume(self) -> ChatRequest:
        cleaned = (self.message or "").strip()
        self.message = cleaned or None
        if not self.resume_paused and not self.message:
            raise ValueError("当 resume_paused=false 时，message 不能为空。")
        return self


class ChatSyncResponse(BaseModel):
    session_id: str
    trace_id: str
    status: str
    answer: str
    total_steps: int
    checkpoint_id: str | None = None
    pending_approval: dict[str, Any] | None = None


class CancelSessionRequest(BaseModel):
    """显式暂停会话请求体（可选）。"""

    reason: str | None = Field(default=None, description="可选暂停原因说明")


class CancelSessionResponse(BaseModel):
    session_id: str
    cancelled: bool
    status: str
    checkpoint_id: str | None = None
    message: str


async def _prepare_chat_state(
    container: ServiceContainer,
    session_id: str,
    body: ChatRequest,
) -> tuple[AgentState, bool]:
    """加载会话最新 Checkpoint 并完成审批拦截、暂停态校验与附件引用挂载。"""
    latest = await container.checkpoint_store.get_latest_checkpoint(session_id)

    if body.resume_paused:
        if latest is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "SESSION_NOT_FOUND",
                    "message": f"未找到会话 '{session_id}' 的 Checkpoint，无法续跑。",
                },
            )
        state = latest.state
        _guard_no_pending_approval(state, session_id)
        if latest.status != "paused" and state.paused_state is None:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "SESSION_NOT_PAUSED",
                    "message": (
                        f"会话 '{session_id}' 当前状态为 '{latest.status}'，"
                        "仅处于 paused 状态的会话支持 resume_paused=true 无损续跑。"
                    ),
                    "session_id": session_id,
                    "current_status": latest.status,
                },
            )
        if state.paused_state is None:
            state.paused_state = PausedState(
                node=state.current_node or container.engine.graph.entry_point,
                partial_text=state.final_answer,
                step_count=state.step_count,
            )
        _attach_refs_to_state(state, body.attachments)
        return state, True

    state = latest.state if latest is not None else AgentState()
    _guard_no_pending_approval(state, session_id)
    _attach_refs_to_state(state, body.attachments)
    return state, False


def _guard_no_pending_approval(state: AgentState, session_id: str) -> None:
    if state.pending_approval is not None:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "PENDING_APPROVAL_EXISTS",
                "message": (
                    f"会话 '{session_id}' 存在挂起的人工审批任务 "
                    f"'{state.pending_approval.approval_id}'，请先调用 POST /api/v1/resume 处理审批。"
                ),
                "session_id": session_id,
                "approval_id": state.pending_approval.approval_id,
                "tool_name": state.pending_approval.tool_name,
            },
        )


def _attach_refs_to_state(state: AgentState, attachments: list[dict[str, Any]] | None) -> None:
    """仅允许轻量 AttachmentRef 进入 state.data['attachments']，严禁将图片 Base64 塞进 State。"""
    if not attachments:
        return

    existing: list[dict[str, Any]] = list(state.data.get("attachments", []))
    seen_ids = {
        str(item.get("attachment_id"))
        for item in existing
        if isinstance(item, dict) and item.get("attachment_id")
    }

    for raw in attachments:
        if _contains_inline_base64(raw):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "INLINE_BASE64_FORBIDDEN",
                    "message": (
                        "严禁在对话请求或 State 中内联图片/文件 Base64，"
                        "请先调用 POST /api/v1/files/upload 上传后仅传递 AttachmentRef 引用。"
                    ),
                },
            )
        att_id = str(raw.get("attachment_id") or "").strip()
        storage_uri = str(raw.get("storage_uri") or "").strip()
        if not att_id or not storage_uri.startswith("attachment://"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "INVALID_ATTACHMENT_REF",
                    "message": "attachments 元素必须包含合法的 attachment_id 与 attachment:// 逻辑引用 URI。",
                },
            )
        if att_id not in seen_ids:
            existing.append(
                {
                    "attachment_id": att_id,
                    "filename": raw.get("filename", ""),
                    "content_type": raw.get("content_type", ""),
                    "kind": raw.get("kind", "binary"),
                    "size_bytes": raw.get("size_bytes", 0),
                    "storage_uri": storage_uri,
                    "metadata": raw.get("metadata", {}),
                }
            )
            seen_ids.add(att_id)

    state.data["attachments"] = existing


@router.post("/chat")
async def chat_sse(
    body: ChatRequest,
    container: ContainerDep,
    ctx: RuntimeContextDep,
) -> StreamingResponse:
    """FastAPI SSE 流式对话接口，直接复用 core.events.AgentEvent 契约，支持主动暂停与无缝续跑。"""
    session_id = (body.session_id or "").strip() or ctx.session_id
    run_ctx = ctx.model_copy(update={"session_id": session_id})

    state, is_paused_resume = await _prepare_chat_state(container, session_id, body)
    cancel_event = container.cancel_manager.register(session_id)

    async def sse_event_stream() -> AsyncGenerator[str, None]:
        try:
            event_stream = (
                container.engine.aresume_paused(
                    state,
                    run_ctx,
                    user_input=body.message,
                    max_steps=body.max_steps,
                    cancel_event=cancel_event,
                )
                if is_paused_resume
                else container.engine.astream(
                    state,
                    run_ctx,
                    user_input=body.message,
                    max_steps=body.max_steps,
                    cancel_event=cancel_event,
                )
            )
            async for event in event_stream:
                yield event.to_sse()
        finally:
            container.cancel_manager.unregister(session_id, cancel_event)

    return StreamingResponse(
        sse_event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Session-Id": run_ctx.session_id,
            "X-Trace-Id": run_ctx.trace_id,
        },
    )


@router.post("/chat/sync", response_model=ChatSyncResponse)
async def chat_sync(
    body: ChatRequest,
    container: ContainerDep,
    ctx: RuntimeContextDep,
) -> ChatSyncResponse:
    """非流式 JSON 对话便捷接口（内部消费同一引擎事件流，支持暂停态续跑）。"""
    session_id = (body.session_id or "").strip() or ctx.session_id
    run_ctx = ctx.model_copy(update={"session_id": session_id})

    state, is_paused_resume = await _prepare_chat_state(container, session_id, body)
    cancel_event = container.cancel_manager.register(session_id)

    last_trace_id = run_ctx.trace_id
    last_status = "completed"
    try:
        event_stream = (
            container.engine.aresume_paused(
                state,
                run_ctx,
                user_input=body.message,
                max_steps=body.max_steps,
                cancel_event=cancel_event,
            )
            if is_paused_resume
            else container.engine.astream(
                state,
                run_ctx,
                user_input=body.message,
                max_steps=body.max_steps,
                cancel_event=cancel_event,
            )
        )
        async for event in event_stream:
            if event.trace_id:
                last_trace_id = event.trace_id
            if event.type.value == "run_end":
                last_status = str(event.data.get("status", last_status))
    finally:
        container.cancel_manager.unregister(session_id, cancel_event)

    return ChatSyncResponse(
        session_id=session_id,
        trace_id=last_trace_id,
        status=last_status,
        answer=state.final_answer,
        total_steps=state.step_count,
        checkpoint_id=state.last_checkpoint_id,
        pending_approval=(
            state.pending_approval.model_dump() if state.pending_approval else None
        ),
    )


@router.post("/sessions/{session_id}/cancel", response_model=CancelSessionResponse)
async def cancel_session_run(
    session_id: str,
    container: ContainerDep,
    body: CancelSessionRequest | None = None,
) -> CancelSessionResponse:
    """显式暂停指定会话的在途执行任务（客户端点击暂停时立即触发后端中断、落盘 paused 并释放锁）。"""
    _ = body
    sid = session_id.strip()
    if container.cancel_manager.cancel(sid):
        return CancelSessionResponse(
            session_id=sid,
            cancelled=True,
            status="cancelling",
            message=f"已向会话 '{sid}' 发送暂停信号，引擎将在安全断点落盘并释放会话锁。",
        )

    latest = await container.checkpoint_store.get_latest_checkpoint(sid)
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "SESSION_NOT_FOUND",
                "message": f"未找到会话 '{sid}' 的在途任务或 Checkpoint。",
            },
        )

    return CancelSessionResponse(
        session_id=sid,
        cancelled=False,
        status=latest.status,
        checkpoint_id=latest.checkpoint_id,
        message=f"会话 '{sid}' 当前无运行中任务（最新状态：{latest.status}）。",
    )


@router.get("/sessions/{session_id}")
async def get_session_state(
    session_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """查询指定会话的最新 Checkpoint 快照与挂起审批状态。"""
    latest = await container.checkpoint_store.get_latest_checkpoint(session_id)
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "SESSION_NOT_FOUND", "message": f"未找到会话 '{session_id}' 的 Checkpoint。"},
        )
    pending = await container.checkpoint_store.get_pending_approval(session_id)
    return {
        "session_id": session_id,
        "checkpoint_id": latest.checkpoint_id,
        "parent_checkpoint_id": latest.parent_checkpoint_id,
        "graph_name": latest.graph_name,
        "user_id": latest.user_id,
        "status": latest.status,
        "created_at": latest.created_at.isoformat(),
        "state_summary": latest.state.summary(),
        "pending_approval": pending.model_dump(mode="json") if pending else None,
    }


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """清理指定会话的全部 Checkpoint 与审批记录。"""
    deleted = await container.checkpoint_store.delete_session(session_id)
    return {"session_id": session_id, "deleted_checkpoints": deleted}
