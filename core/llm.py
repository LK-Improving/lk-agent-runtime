from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from config.settings import Settings


class LLMConfigError(RuntimeError):
    """LLM 客户端配置缺失或非法。"""


class ToolCallRequest(BaseModel):
    """单次模型发起的工具调用请求。"""

    id: str
    name: str
    arguments_raw: str = "{}"
    arguments: dict[str, Any] = Field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_raw,
            },
        }


class LLMResponse(BaseModel):
    """一次完整 LLM 调用的聚合响应。"""

    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    model: str = ""


class LLMStreamChunk(BaseModel):
    """LLM 流式输出块（增量文本或结束汇总）。"""

    type: Literal["text_delta", "done"]
    delta: str = ""
    response: LLMResponse | None = None


MockLLMHandler = Callable[
    [list[dict[str, Any]], list[dict[str, Any]] | None],
    AsyncIterator[LLMStreamChunk],
]


def _safe_parse_json_dict(raw: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


class LLMClient:
    """统一 AsyncOpenAI 封装：支持流式文本、流式工具调用组装、无工具兜底请求与本地 Mock 模式。"""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        timeout: float = 60.0,
        max_retries: int = 2,
        mock_mode: bool = False,
        mock_handler: MockLLMHandler | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.mock_mode = mock_mode
        self._mock_handler = mock_handler
        self._client: AsyncOpenAI | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        mock_mode: bool | None = None,
        mock_handler: MockLLMHandler | None = None,
    ) -> LLMClient:
        return cls(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            mock_mode=settings.llm_mock_mode if mock_mode is None else mock_mode,
            mock_handler=mock_handler,
        )

    def _get_client(self) -> AsyncOpenAI:
        if not self.api_key or self.api_key == "sk-your-api-key-here":
            raise LLMConfigError(
                "未配置有效的 LLM_API_KEY。请在根目录创建 .env 并填入 LLM_API_KEY，"
                "或使用 `uv run python cli.py --mock`（设置 LLM_MOCK_MODE=true）进入本地演练模式。"
            )
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        return self._client

    async def astream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        tool_choice: str | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        """流式对话接口。当 tools 为 None 或空列表时，绝不向 API 发送 tools 字段（支持熔断兜底）。"""
        if self.mock_mode:
            if self._mock_handler is not None:
                async for chunk in self._mock_handler(messages, tools):
                    yield chunk
                return
            async for chunk in self._stream_mock(messages=messages, tools=tools):
                yield chunk
            return

        client = self._get_client()
        target_model = model or self.model
        target_temp = self.temperature if temperature is None else temperature

        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": target_temp,
            "stream": True,
        }
        # OpenAI 兼容接口严禁传空数组 tools=[]；且兜底总结时必须完全省略 tools
        if tools:
            request_kwargs["tools"] = tools
            if tool_choice is not None:
                request_kwargs["tool_choice"] = tool_choice

        stream = await client.chat.completions.create(**request_kwargs)

        content_parts: list[str] = []
        tool_call_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage_dict: dict[str, int] | None = None

        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage_dict = {
                    "prompt_tokens": getattr(chunk.usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(chunk.usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(chunk.usage, "total_tokens", 0) or 0,
                }
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if delta is None:
                continue

            if delta.content:
                content_parts.append(delta.content)
                yield LLMStreamChunk(type="text_delta", delta=delta.content)

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    buf = tool_call_buffers.setdefault(
                        idx,
                        {"id": "", "name": "", "arguments": ""},
                    )
                    if tc_delta.id:
                        buf["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            buf["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            buf["arguments"] += tc_delta.function.arguments

        tool_calls: list[ToolCallRequest] = []
        for idx in sorted(tool_call_buffers.keys()):
            buf = tool_call_buffers[idx]
            raw_args = buf["arguments"] or "{}"
            tool_calls.append(
                ToolCallRequest(
                    id=buf["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=buf["name"],
                    arguments_raw=raw_args,
                    arguments=_safe_parse_json_dict(raw_args),
                )
            )

        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(
                content="".join(content_parts),
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage_dict,
                model=target_model,
            ),
        )

    async def achat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        final_resp: LLMResponse | None = None
        async for chunk in self.astream_chat(
            messages=messages,
            tools=tools,
            model=model,
            temperature=temperature,
            tool_choice=tool_choice,
        ):
            if chunk.type == "done" and chunk.response is not None:
                final_resp = chunk.response
        return final_resp or LLMResponse(model=model or self.model)

    # ------------------------------------------------------------------
    # 本地零依赖流式 Mock 后端（仅在 LLM_MOCK_MODE=true / --mock 时启用）
    # ------------------------------------------------------------------
    @staticmethod
    async def stream_text_chunks(
        text: str,
        *,
        chunk_size: int = 6,
        delay: float = 0.01,
        finish_reason: str = "stop",
        model: str = "mock-llm",
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        """确定性流式分块文本输出工具（可供通用内核与 domain 层 Mock 处理器复用）。"""
        for i in range(0, len(text), chunk_size):
            piece = text[i : i + chunk_size]
            yield LLMStreamChunk(type="text_delta", delta=piece)
            if delay > 0:
                await asyncio.sleep(delay)
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(
                content=text,
                tool_calls=[],
                finish_reason=finish_reason,
                model=model,
            ),
        )

    async def _stream_text_mock(
        self,
        text: str,
        *,
        finish_reason: str = "stop",
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        async for chunk in self.stream_text_chunks(text, finish_reason=finish_reason):
            yield chunk

    async def _stream_mock(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        system_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
        system_joined = "\n".join(system_texts)

        # 仅查看当前轮次（最后一个 user 消息起）的上下文，避免历史工具结果干扰当前轮
        last_user_idx = -1
        for i, msg in enumerate(messages):
            if msg.get("role") == "user":
                last_user_idx = i
        turn_messages = messages[last_user_idx:] if last_user_idx >= 0 else messages
        user_text = str(turn_messages[0].get("content", "")) if turn_messages else ""
        turn_tool_msgs = [m for m in turn_messages if m.get("role") == "tool"]

        available_tools = [
            t.get("function", {}).get("name", "")
            for t in (tools or [])
            if isinstance(t, dict)
        ]

        order_match = re.search(r"ORD-\d+", user_text, flags=re.IGNORECASE)
        order_id = order_match.group(0).upper() if order_match else "ORD-1001"

        # 1. max_steps 熔断后的无工具兜底总结请求
        if tools is None and any(
            kw in system_joined for kw in ("最大", "max_steps", "禁止调用任何工具")
        ):
            summary_text = (
                f"[Mock 兜底总结 | tools=None] 已触发 max_steps 熔断机制，本次请求未携带任何 tools 参数。\n"
                f"在熔断前共执行了 {len(turn_tool_msgs)} 次工具调用。"
                f"建议缩小查询范围或调整 ENGINE_MAX_STEPS 后重试。"
            )
            async for chunk in self._stream_text_mock(summary_text):
                yield chunk
            return

        # 2. 暂停后直接续跑的通用接续响应
        if "请紧接上一条已暂停的未完成回复继续输出剩余内容" in user_text:
            continuation = "\n[Mock 续跑完成] 已基于暂停前保存的上下文继续输出剩余内容。"
            async for chunk in self._stream_text_mock(continuation):
                yield chunk
            return

        lower_user = user_text.lower()

        # 2. 死循环测试：持续发起工具调用以验证 max_steps 熔断与无工具兜底
        if any(kw in lower_user for kw in ("死循环", "无限", "loop")):
            next_id = f"ORD-{1001 + len(turn_tool_msgs)}"
            args = {"order_id": next_id}
            tc = ToolCallRequest(
                id=f"mock_call_{uuid.uuid4().hex[:8]}",
                name="lookup_order",
                arguments_raw=json.dumps(args, ensure_ascii=False),
                arguments=args,
            )
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(
                    content="",
                    tool_calls=[tc],
                    finish_reason="tool_calls",
                    model="mock-llm",
                ),
            )
            return

        # 3. 模拟越权强调：即使 Layer 1 隐藏了 refund_order，也故意请求它以验证 Layer 2 拦截
        if any(kw in lower_user for kw in ("越权", "强制退款", "bypass")):
            if not turn_tool_msgs:
                args = {"order_id": order_id, "reason": "模拟越权/提示词注入测试"}
                tc = ToolCallRequest(
                    id=f"mock_call_{uuid.uuid4().hex[:8]}",
                    name="refund_order",
                    arguments_raw=json.dumps(args, ensure_ascii=False),
                    arguments=args,
                )
                yield LLMStreamChunk(
                    type="done",
                    response=LLMResponse(
                        content="",
                        tool_calls=[tc],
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
            async for chunk in self._stream_text_mock(reply):
                yield chunk
            return

        # 4. 正常退款请求：演示第一重 RBAC（发给 LLM 前过滤）
        if any(kw in lower_user for kw in ("退款", "refund")):
            if "refund_order" in available_tools:
                if not turn_tool_msgs:
                    args = {"order_id": order_id, "reason": "客户申请退款"}
                    tc = ToolCallRequest(
                        id=f"mock_call_{uuid.uuid4().hex[:8]}",
                        name="refund_order",
                        arguments_raw=json.dumps(args, ensure_ascii=False),
                        arguments=args,
                    )
                    yield LLMStreamChunk(
                        type="done",
                        response=LLMResponse(
                            content="",
                            tool_calls=[tc],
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
                async for chunk in self._stream_text_mock(reply):
                    yield chunk
                return

            reply = (
                f"[Mock LLM] 当前身份可见工具仅为 {available_tools or ['无']}，"
                f"`refund_order` 已被第一重 RBAC（发给 LLM 前过滤）自动隐藏，因此我无法发起退款。\n"
                f"提示：可输入 `强制退款 {order_id}` 验证第二重执行前拦截，或输入 `/as admin` 切换管理员身份。"
            )
            async for chunk in self._stream_text_mock(reply):
                yield chunk
            return

        # 5. 订单查询请求
        if any(kw in lower_user for kw in ("订单", "order")):
            if not turn_tool_msgs and "lookup_order" in available_tools:
                args = {"order_id": order_id}
                tc = ToolCallRequest(
                    id=f"mock_call_{uuid.uuid4().hex[:8]}",
                    name="lookup_order",
                    arguments_raw=json.dumps(args, ensure_ascii=False),
                    arguments=args,
                )
                yield LLMStreamChunk(
                    type="done",
                    response=LLMResponse(
                        content="",
                        tool_calls=[tc],
                        finish_reason="tool_calls",
                        model="mock-llm",
                    ),
                )
                return
            if turn_tool_msgs:
                tool_out = str(turn_tool_msgs[-1].get("content", ""))
                reply = f"[Mock LLM] 已查询到订单 {order_id} 信息：\n{tool_out}"
                async for chunk in self._stream_text_mock(reply):
                    yield chunk
                return

        # 6. 默认对话：展示渲染后的提示词首行（方便直观验证 /reload 热重载效果）
        first_prompt_line = system_texts[0].splitlines()[0] if system_texts and system_texts[0] else ""
        reply = (
            f"[Mock LLM] 收到你的消息：「{user_text}」。\n"
            f"- 当前系统提示词首行：{first_prompt_line}\n"
            f"- 当前角色可见工具：{available_tools or ['无']}\n"
            f"- 可试着输入：`查订单 ORD-1001`、`退款 ORD-1001`、`强制退款 ORD-1001`、`测试死循环`。"
        )
        async for chunk in self._stream_text_mock(reply):
            yield chunk
