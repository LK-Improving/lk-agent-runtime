from __future__ import annotations

import asyncio
import json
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
        """通用 Mock 流：只产出文本增量与完成块，不包含订单或退款剧本。"""
        del tools
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_text = str(message.get("content", ""))
                break
        reply = f"[Mock LLM] {user_text}".rstrip()
        async for chunk in self._stream_text_mock(reply):
            yield chunk
