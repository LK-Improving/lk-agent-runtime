from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any

from core.llm import LLMClient, LLMResponse, LLMStreamChunk, ToolCallRequest


async def sample_order_mock_handler(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> AsyncIterator[LLMStreamChunk]:
    """示例订单助手的本地 Mock。仅通过 LLMClient.mock_handler 注入，不进入 core。"""
    system_texts = [str(message.get("content", "")) for message in messages if message.get("role") == "system"]
    system_joined = "\n".join(system_texts)

    last_user_idx = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_idx = index
    turn_messages = messages[last_user_idx:] if last_user_idx >= 0 else messages
    user_text = str(turn_messages[0].get("content", "")) if turn_messages else ""
    turn_tool_msgs = [message for message in turn_messages if message.get("role") == "tool"]

    available_tools = [
        tool.get("function", {}).get("name", "")
        for tool in (tools or [])
        if isinstance(tool, dict)
    ]

    order_match = re.search(r"ORD-\d+", user_text, flags=re.IGNORECASE)
    order_id = order_match.group(0).upper() if order_match else "ORD-1001"

    if tools is None and any(keyword in system_joined for keyword in ("最大", "max_steps", "禁止调用任何工具")):
        summary_text = (
            f"[Mock 兜底总结 | tools=None] 已触发 max_steps 熔断机制，本次请求未携带任何 tools 参数。\n"
            f"在熔断前共执行了 {len(turn_tool_msgs)} 次工具调用。"
            f"建议缩小查询范围或调整 ENGINE_MAX_STEPS 后重试。"
        )
        async for chunk in LLMClient.stream_text_chunks(summary_text):
            yield chunk
        return

    if "请紧接上一条已暂停的未完成回复继续输出剩余内容" in user_text:
        continuation = "\n[Mock 续跑完成] 已基于暂停前保存的上下文继续输出剩余内容。"
        async for chunk in LLMClient.stream_text_chunks(continuation):
            yield chunk
        return

    lower_user = user_text.lower()

    if any(keyword in lower_user for keyword in ("死循环", "无限", "loop")):
        next_id = f"ORD-{1001 + len(turn_tool_msgs)}"
        args = {"order_id": next_id}
        tool_call = ToolCallRequest(
            id=f"mock_call_{uuid.uuid4().hex[:8]}",
            name="lookup_order",
            arguments_raw=json.dumps(args, ensure_ascii=False),
            arguments=args,
        )
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(
                content="",
                tool_calls=[tool_call],
                finish_reason="tool_calls",
                model="mock-llm",
            ),
        )
        return

    if any(keyword in lower_user for keyword in ("越权", "强制退款", "bypass")):
        if not turn_tool_msgs:
            args = {"order_id": order_id, "reason": "模拟越权/提示词注入测试"}
            tool_call = ToolCallRequest(
                id=f"mock_call_{uuid.uuid4().hex[:8]}",
                name="refund_order",
                arguments_raw=json.dumps(args, ensure_ascii=False),
                arguments=args,
            )
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(
                    content="",
                    tool_calls=[tool_call],
                    finish_reason="tool_calls",
                    model="mock-llm",
                ),
            )
            return

        last_tool = turn_tool_msgs[-1]
        tool_out = str(last_tool.get("content", ""))
        if "权限不足" in tool_out:
            reply = (
                f"[Mock LLM] 已收到内核第二重 RBAC 执行拦截反馈：\n> {tool_out}\n"
                f"该敏感操作未执行。如需管理员权限，请先输入 `/as admin` 后重试。"
            )
        else:
            reply = f"[Mock LLM] 管理员退款工具已执行完成，返回结果：\n{tool_out}"
        async for chunk in LLMClient.stream_text_chunks(reply):
            yield chunk
        return

    if any(keyword in lower_user for keyword in ("退款", "refund")):
        if "refund_order" in available_tools:
            if not turn_tool_msgs:
                args = {"order_id": order_id, "reason": "客户申请退款"}
                tool_call = ToolCallRequest(
                    id=f"mock_call_{uuid.uuid4().hex[:8]}",
                    name="refund_order",
                    arguments_raw=json.dumps(args, ensure_ascii=False),
                    arguments=args,
                )
                yield LLMStreamChunk(
                    type="done",
                    response=LLMResponse(
                        content="",
                        tool_calls=[tool_call],
                        finish_reason="tool_calls",
                        model="mock-llm",
                    ),
                )
                return
            tool_out = str(turn_tool_msgs[-1].get("content", ""))
            if "人工审批已拒绝" in tool_out:
                reply = f"[Mock LLM] 本次退款操作已被人工审批拒绝，未执行退款。\n审批反馈：{tool_out}"
            else:
                reply = f"[Mock LLM] 退款已处理完成，工具返回详情：\n{tool_out}"
            async for chunk in LLMClient.stream_text_chunks(reply):
                yield chunk
            return

        reply = (
            f"[Mock LLM] 当前身份可见工具仅为 {available_tools or ['无']}，"
            f"`refund_order` 已被第一重 RBAC（发给 LLM 前过滤）自动隐藏，因此我无法发起退款。\n"
            f"提示：可输入 `强制退款 {order_id}` 验证第二重执行前拦截，或输入 `/as admin` 切换管理员身份。"
        )
        async for chunk in LLMClient.stream_text_chunks(reply):
            yield chunk
        return

    if any(keyword in lower_user for keyword in ("订单", "order")):
        if not turn_tool_msgs and "lookup_order" in available_tools:
            args = {"order_id": order_id}
            tool_call = ToolCallRequest(
                id=f"mock_call_{uuid.uuid4().hex[:8]}",
                name="lookup_order",
                arguments_raw=json.dumps(args, ensure_ascii=False),
                arguments=args,
            )
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(
                    content="",
                    tool_calls=[tool_call],
                    finish_reason="tool_calls",
                    model="mock-llm",
                ),
            )
            return
        if turn_tool_msgs:
            tool_out = str(turn_tool_msgs[-1].get("content", ""))
            reply = f"[Mock LLM] 已查询到订单 {order_id} 信息：\n{tool_out}"
            async for chunk in LLMClient.stream_text_chunks(reply):
                yield chunk
            return

    first_prompt_line = system_texts[0].splitlines()[0] if system_texts and system_texts[0] else ""
    reply = (
        f"[Mock LLM] 收到你的消息：「{user_text}」。\n"
        f"- 当前系统提示词首行：{first_prompt_line}\n"
        f"- 当前角色可见工具：{available_tools or ['无']}\n"
        f"- 可试着输入：`查订单 ORD-1001`、`退款 ORD-1001`、`强制退款 ORD-1001`、`测试死循环`。"
    )
    async for chunk in LLMClient.stream_text_chunks(reply):
        yield chunk
