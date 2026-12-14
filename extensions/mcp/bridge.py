from __future__ import annotations

import logging
from typing import Any

from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.mcp.client import (
    BaseMCPTransport,
    InMemoryMCPTransport,
    MCPServerConfig,
    SDKMCPTransport,
)

logger = logging.getLogger("agent.extensions.mcp")


class MCPBridgeManager:
    """将多个外部 MCP Server 工具安全桥接至 core.registry.ToolRegistry。

    安全保证：
    1. 统一应用每个 Server 的 RBAC `roles`（默认仅 admin）与 `requires_approval` 策略。
    2. 通过 core.registry.register_dynamic_tool 自动剥离外部 Schema 中的 `ctx` 字段，
       且转发调用远端 MCP Server 时绝不向外部泄露内部 RuntimeContext。
    3. 支持按前缀防命名冲突，并在 shutdown 时干净注销全部桥接工具与连接。
    """

    def __init__(self) -> None:
        self._servers: dict[str, tuple[MCPServerConfig, BaseMCPTransport]] = {}
        self._registered_tools: dict[str, list[str]] = {}

    @property
    def server_names(self) -> list[str]:
        return list(self._servers.keys())

    @property
    def registered_tool_names(self) -> list[str]:
        names: list[str] = []
        for items in self._registered_tools.values():
            names.extend(items)
        return names

    def add_server(
        self,
        config: MCPServerConfig,
        transport: BaseMCPTransport | None = None,
    ) -> None:
        if transport is None:
            if config.transport == "memory":
                transport = InMemoryMCPTransport()
            else:
                transport = SDKMCPTransport(config)
        self._servers[config.name] = (config, transport)

    async def connect_and_register(self, registry: ToolRegistry) -> list[str]:
        """连接全部已启用的 MCP Server 并将其工具注册到 ToolRegistry。"""
        all_registered: list[str] = []
        for server_name, (config, transport) in self._servers.items():
            if not config.enabled:
                continue

            await transport.connect()
            remote_tools = await transport.list_tools()
            server_tool_names: list[str] = []

            for tool_def in remote_tools:
                local_name = f"{config.effective_prefix}{tool_def.name}"
                desc = f"[MCP:{server_name}] {tool_def.description or tool_def.name}"
                handler = self._make_proxy_handler(transport, tool_def.name)

                registry.register_dynamic_tool(
                    name=local_name,
                    description=desc,
                    parameters_schema=tool_def.input_schema,
                    handler=handler,
                    roles=config.roles,
                    tags=["mcp", server_name],
                    requires_approval=config.requires_approval,
                )
                server_tool_names.append(local_name)

            self._registered_tools[server_name] = server_tool_names
            all_registered.extend(server_tool_names)
            logger.info(
                "MCP Server '%s' 已连接并桥接 %d 个工具（roles=%s, requires_approval=%s）",
                server_name,
                len(server_tool_names),
                config.roles,
                config.requires_approval,
            )
        return all_registered

    @staticmethod
    def _make_proxy_handler(
        transport: BaseMCPTransport,
        remote_tool_name: str,
    ) -> Any:
        async def _proxy(arguments: dict[str, Any], _ctx: RuntimeContext) -> Any:
            # 显式仅转发已校验业务入参，不向不可信外部 MCP Server 泄露可信 RuntimeContext
            return await transport.call_tool(remote_tool_name, arguments)

        return _proxy

    async def disconnect_and_unregister(self, registry: ToolRegistry) -> None:
        """注销所有已桥接工具并关闭全部 MCP Server 连接。"""
        for server_name, tool_names in list(self._registered_tools.items()):
            for name in tool_names:
                registry.unregister_tool(name)
            self._registered_tools.pop(server_name, None)

        for server_name, (_, transport) in self._servers.items():
            try:
                await transport.close()
            except Exception as exc:
                logger.warning("关闭 MCP Server '%s' 连接失败（已忽略）: %s", server_name, exc)
