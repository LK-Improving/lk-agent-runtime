from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class MCPDependencyError(ModuleNotFoundError):
    """未安装可选依赖 `mcp` 时抛出，由 loader 识别并安全降级。"""

    def __init__(self, missing_module: str = "mcp") -> None:
        super().__init__(
            f"缺少可选依赖 '{missing_module}'，请执行 `uv sync --extra mcp` 安装 MCP 扩展依赖。",
            name=missing_module,
        )


class MCPServerConfig(BaseModel):
    """单个外部 MCP Server 连接与安全策略配置。"""

    name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    transport: Literal["stdio", "sse", "streamable_http", "memory"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    # 安全默认：外部 MCP 工具默认仅对 admin 开放，避免误暴露给 guest/普通用户
    roles: list[str] = Field(default_factory=lambda: ["admin"])
    requires_approval: bool = False
    tool_prefix: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    enabled: bool = True

    @property
    def effective_prefix(self) -> str:
        return self.tool_prefix if self.tool_prefix is not None else f"mcp_{self.name}_"


class MCPToolDefinition(BaseModel):
    """从 MCP Server 发现的远端工具定义。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class BaseMCPTransport(ABC):
    """MCP 传输层抽象（隔离官方 SDK 进程/HTTP 连接与本地内存测试替身）。"""

    @abstractmethod
    async def connect(self) -> None:
        """建立连接并完成 MCP initialize 握手。"""

    @abstractmethod
    async def close(self) -> None:
        """关闭连接并回收子进程或 HTTP 会话。"""

    @abstractmethod
    async def list_tools(self) -> list[MCPToolDefinition]:
        """拉取远端 MCP Server 暴露的工具清单。"""

    @abstractmethod
    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """调用远端 MCP 工具并返回序列化友好的结果。"""


class InMemoryMCPTransport(BaseMCPTransport):
    """零依赖内存 MCP 传输实现（用于单测、本地 Stub 与无外部进程演练）。"""

    def __init__(
        self,
        tools: list[MCPToolDefinition] | None = None,
        handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
    ) -> None:
        self._tools = list(tools or [])
        self._handlers = dict(handlers or {})
        self.connected: bool = False
        self.call_log: list[tuple[str, dict[str, Any]]] = []

    async def connect(self) -> None:
        self.connected = True

    async def close(self) -> None:
        self.connected = False

    async def list_tools(self) -> list[MCPToolDefinition]:
        if not self.connected:
            raise RuntimeError("InMemoryMCPTransport 尚未连接，请先调用 connect()。")
        return list(self._tools)

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if not self.connected:
            raise RuntimeError("InMemoryMCPTransport 尚未连接，请先调用 connect()。")
        self.call_log.append((tool_name, dict(arguments)))
        handler = self._handlers.get(tool_name)
        if handler is None:
            raise KeyError(f"MCP 工具 '{tool_name}' 未注册处理器。")
        result = handler(arguments)
        if inspect.isawaitable(result):
            return await result
        return result


class SDKMCPTransport(BaseMCPTransport):
    """基于官方 `mcp` Python SDK 的真实传输层（完全延迟导入，缺依赖不破坏 core/）。"""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._exit_stack: contextlib.AsyncExitStack | None = None
        self._session: Any = None

    def _require_mcp_sdk(self) -> tuple[Any, Any]:
        try:
            mcp_mod = importlib.import_module("mcp")
        except ModuleNotFoundError as exc:
            raise MCPDependencyError(exc.name or "mcp") from exc
        return mcp_mod.ClientSession, mcp_mod.StdioServerParameters

    async def connect(self) -> None:
        client_session_cls, stdio_params_cls = self._require_mcp_sdk()
        stack = contextlib.AsyncExitStack()
        try:
            if self.config.transport == "stdio":
                if not self.config.command:
                    raise ValueError(f"MCP Server '{self.config.name}' 使用 stdio 时必须配置 command。")
                stdio_mod = importlib.import_module("mcp.client.stdio")
                server_params = stdio_params_cls(
                    command=self.config.command,
                    args=self.config.args,
                    env={**os.environ, **self.config.env} if self.config.env else None,
                )
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_mod.stdio_client(server_params)
                )
            elif self.config.transport == "sse":
                if not self.config.url:
                    raise ValueError(f"MCP Server '{self.config.name}' 使用 sse 时必须配置 url。")
                sse_mod = importlib.import_module("mcp.client.sse")
                read_stream, write_stream = await stack.enter_async_context(
                    sse_mod.sse_client(self.config.url)
                )
            elif self.config.transport == "streamable_http":
                if not self.config.url:
                    raise ValueError(
                        f"MCP Server '{self.config.name}' 使用 streamable_http 时必须配置 url。"
                    )
                http_mod = importlib.import_module("mcp.client.streamable_http")
                read_stream, write_stream, _ = await stack.enter_async_context(
                    http_mod.streamablehttp_client(self.config.url)
                )
            else:
                raise ValueError(f"SDKMCPTransport 不支持传输类型: {self.config.transport}")

            session = await stack.enter_async_context(
                client_session_cls(read_stream, write_stream)
            )
            await asyncio.wait_for(session.initialize(), timeout=self.config.timeout_seconds)
            self._exit_stack = stack
            self._session = session
        except Exception:
            await stack.aclose()
            raise

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._session = None

    async def list_tools(self) -> list[MCPToolDefinition]:
        if self._session is None:
            raise RuntimeError(f"MCP Server '{self.config.name}' 尚未连接。")
        response = await asyncio.wait_for(
            self._session.list_tools(),
            timeout=self.config.timeout_seconds,
        )
        definitions: list[MCPToolDefinition] = []
        for tool in getattr(response, "tools", []):
            raw_schema = getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
            definitions.append(
                MCPToolDefinition(
                    name=str(tool.name),
                    description=str(getattr(tool, "description", "") or ""),
                    input_schema=dict(raw_schema),
                )
            )
        return definitions

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if self._session is None:
            raise RuntimeError(f"MCP Server '{self.config.name}' 尚未连接。")
        result = await asyncio.wait_for(
            self._session.call_tool(tool_name, arguments=arguments),
            timeout=self.config.timeout_seconds,
        )
        is_error = bool(getattr(result, "isError", False))
        content_blocks = getattr(result, "content", None) or []
        rendered_parts: list[str] = []
        for block in content_blocks:
            text_val = getattr(block, "text", None)
            if text_val is not None:
                rendered_parts.append(str(text_val))
            elif hasattr(block, "model_dump"):
                rendered_parts.append(json.dumps(block.model_dump(), ensure_ascii=False))
            else:
                rendered_parts.append(str(block))
        output_text = "\n".join(rendered_parts) if rendered_parts else ""
        if is_error:
            raise RuntimeError(f"MCP 远端工具 '{tool_name}' 返回错误: {output_text}")
        return output_text


def load_mcp_server_configs(raw_config: str | None = None) -> list[MCPServerConfig]:
    """从环境变量 MCP_SERVERS_CONFIG（内联 JSON 数组或 JSON 文件路径）解析 MCP Server 配置。"""
    source = raw_config if raw_config is not None else os.getenv("MCP_SERVERS_CONFIG", "")
    cleaned = source.strip()
    if not cleaned:
        return []

    if cleaned.startswith("[") or cleaned.startswith("{"):
        parsed = json.loads(cleaned)
    else:
        path = Path(cleaned)
        if not path.is_file():
            raise FileNotFoundError(f"MCP_SERVERS_CONFIG 指定的配置文件不存在: {path}")
        parsed = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(parsed, dict):
        items = parsed.get("servers", [parsed])
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("MCP_SERVERS_CONFIG 必须为 JSON 数组或包含 servers 字段的 JSON 对象。")

    return [MCPServerConfig.model_validate(item) for item in items]
