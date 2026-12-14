from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from core.context import RuntimeContext
from core.registry import register_tool

# 内存级 Mock 订单数据集（Phase 1 零外部数据库依赖）
_MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "item": "云原生 Agent 实战课程",
        "amount": 299.0,
        "status": "paid",
        "customer_phone": "138-0013-8001",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "item": "企业级 AI 网关年度授权",
        "amount": 4999.0,
        "status": "shipped",
        "customer_phone": "139-0013-9002",
    },
}


@register_tool(
    name="lookup_order",
    description="查询订单详情（普通用户仅可见脱敏手机号，管理员可见完整信息）。",
    roles=["guest", "user", "admin"],
    tags=["order", "read"],
)
def lookup_order(
    ctx: RuntimeContext,
    order_id: Annotated[str, Field(description="订单编号，例如 ORD-1001")],
) -> dict[str, Any]:
    """查询 Mock 订单信息，演示 ctx 自动隐藏与按角色数据脱敏。"""
    normalized_id = order_id.strip().upper()
    record = _MOCK_ORDERS.get(normalized_id)
    if record is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "message": f"未找到订单 {normalized_id}（可试 ORD-1001 或 ORD-1002）。",
            "queried_by": ctx.user_id,
        }

    result = dict(record)
    # 字段级数据脱敏：依赖内核注入的可信 ctx.roles，而非 LLM 入参
    if not ctx.has_role("admin"):
        phone = str(result["customer_phone"])
        result["customer_phone"] = f"{phone[:3]}-****-{phone[-4:]}"

    result["found"] = True
    result["queried_by"] = ctx.user_id
    result["queried_roles"] = list(ctx.roles)
    return result


@register_tool(
    name="refund_order",
    description="对指定订单执行退款操作（高危写操作，仅限 admin 角色调用且需人工审批）。",
    roles=["admin"],
    tags=["order", "write", "sensitive"],
    requires_approval=True,
)
async def refund_order(
    ctx: RuntimeContext,
    order_id: Annotated[str, Field(description="待退款订单编号，例如 ORD-1001")],
    reason: Annotated[str, Field(description="退款原因说明")],
    amount: Annotated[
        float | None,
        Field(description="可选部分退款金额；不传则默认全额退款"),
    ] = None,
) -> dict[str, Any]:
    """执行 Mock 订单退款，演示严格 RBAC 角色隔离与可信操作人审计。"""
    normalized_id = order_id.strip().upper()
    record = _MOCK_ORDERS.get(normalized_id)
    if record is None:
        return {
            "ok": False,
            "order_id": normalized_id,
            "message": f"退款失败：订单 {normalized_id} 不存在。",
            "operator": ctx.user_id,
        }

    refund_amount = float(record["amount"]) if amount is None else float(amount)
    return {
        "ok": True,
        "order_id": normalized_id,
        "refund_amount": refund_amount,
        "reason": reason,
        "status": "refunded_mock",
        "operator": ctx.user_id,
        "operator_roles": list(ctx.roles),
        "trace_id": ctx.trace_id,
    }
