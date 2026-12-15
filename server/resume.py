from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server.dependencies import ContainerDep, RuntimeContextDep

router = APIRouter(prefix="/api/v1", tags=["approval"])


class ResumeRequest(BaseModel):
    """人工审批恢复请求体。"""

    session_id: str = Field(..., min_length=1, description="被中断挂起的会话 ID")
    approved: bool = Field(..., description="true=批准执行挂起工具；false=拒绝执行")
    approval_id: str | None = Field(
        default=None,
        description="可选审批单号（传入时需与当前挂起审批单一致，防止并发误批）",
    )
    comment: str | None = Field(default=None, description="审批意见或拒绝原因")
    edited_arguments: dict[str, Any] | None = Field(
        default=None,
        description="批准时可选覆盖工具入参（例如管理员调低退款金额）",
    )
    stream: bool = Field(default=True, description="默认返回 SSE 事件流；false 时返回 JSON")
    max_steps: int | None = Field(default=None, ge=1, le=50)


class ResumeSyncResponse(BaseModel):
    session_id: str
    trace_id: str
    approval_id: str
    decision: str
    status: str
    answer: str
    checkpoint_id: str | None = None


@router.get("/approvals/{session_id}")
async def get_pending_approval(
    session_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """查询指定会话当前待人工审批的挂起任务详情。"""
    pending = await container.checkpoint_store.get_pending_approval(session_id)
    if pending is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "NO_PENDING_APPROVAL",
                "message": f"会话 '{session_id}' 当前没有待人工审批的任务。",
            },
        )
    return pending.model_dump(mode="json")


@router.post("/resume")
async def resume_approval(
    body: ResumeRequest,
    container: ContainerDep,
    ctx: RuntimeContextDep,
) -> Any:
    """人工审批恢复接口：校验审批人 RBAC -> 执行/拒绝工具 -> 流式恢复后续图节点。"""
    session_id = body.session_id.strip()
    latest = await container.checkpoint_store.get_latest_checkpoint(session_id)
    if latest is None or latest.state.pending_approval is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "NO_PENDING_APPROVAL",
                "message": f"会话 '{session_id}' 不存在或当前没有待审批中断状态。",
            },
        )

    state = latest.state
    pending = state.pending_approval
    if body.approval_id is not None and body.approval_id != pending.approval_id:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "APPROVAL_ID_MISMATCH",
                "message": (
                    f"approval_id 不匹配：传入 '{body.approval_id}'，"
                    f"当前待审批为 '{pending.approval_id}'。"
                ),
            },
        )

    # 关键安全校验：在打开 SSE 流前校验审批人 RBAC 权限，杜绝低权限越权审批高危工具
    reviewer_ctx = ctx.model_copy(update={"session_id": session_id})
    spec = container.engine.registry.get_tool(pending.tool_name)
    if spec is not None and not spec.is_allowed(reviewer_ctx):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "APPROVAL_PERMISSION_DENIED",
                "message": (
                    f"审批人 '{reviewer_ctx.user_id}'（角色 {list(reviewer_ctx.roles)}）"
                    f"无权审批工具 '{pending.tool_name}'（需要角色 {list(spec.roles)}）。"
                ),
                "tool_name": pending.tool_name,
                "required_roles": list(spec.roles),
                "reviewer_roles": list(reviewer_ctx.roles),
            },
        )

    if body.stream:
        cancel_event = container.cancel_manager.register(session_id)

        async def sse_resume_stream() -> AsyncGenerator[str, None]:
            try:
                async for event in container.engine.aresume(
                    state,
                    reviewer_ctx,
                    approved=body.approved,
                    approval_id=pending.approval_id,
                    comment=body.comment,
                    edited_arguments=body.edited_arguments,
                    max_steps=body.max_steps,
                    cancel_event=cancel_event,
                ):
                    yield event.to_sse()
            finally:
                container.cancel_manager.unregister(session_id, cancel_event)

        return StreamingResponse(
            sse_resume_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Session-Id": session_id,
                "X-Approval-Id": pending.approval_id,
            },
        )

    last_trace_id = reviewer_ctx.trace_id
    last_status = "completed"
    cancel_event = container.cancel_manager.register(session_id)
    try:
        async for event in container.engine.aresume(
            state,
            reviewer_ctx,
            approved=body.approved,
            approval_id=pending.approval_id,
            comment=body.comment,
            edited_arguments=body.edited_arguments,
            max_steps=body.max_steps,
            cancel_event=cancel_event,
        ):
            if event.trace_id:
                last_trace_id = event.trace_id
            if event.type.value == "run_end":
                last_status = str(event.data.get("status", last_status))
    finally:
        container.cancel_manager.unregister(session_id, cancel_event)

    return ResumeSyncResponse(
        session_id=session_id,
        trace_id=last_trace_id,
        approval_id=pending.approval_id,
        decision="approved" if body.approved else "rejected",
        status=last_status,
        answer=state.final_answer,
        checkpoint_id=state.last_checkpoint_id,
    )
