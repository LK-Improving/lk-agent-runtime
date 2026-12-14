from __future__ import annotations

import logging

from extensions.loader import ExtensionContext
from extensions.mcp.bridge import MCPBridgeManager
from extensions.mcp.client import (
    BaseMCPTransport,
    InMemoryMCPTransport,
    MCPDependencyError,
    MCPServerConfig,
    MCPToolDefinition,
    SDKMCPTransport,
    load_mcp_server_configs,
)

EXTENSION_NAME = "mcp"
EXTENSION_VERSION = "0.1.0"

logger = logging.getLogger("agent.extensions.mcp")


def setup(ext_ctx: ExtensionContext) -> MCPBridgeManager:
    """扩展同步装配入口：解析 MCP_SERVERS_CONFIG 并挂载桥接管理器至 ext_ctx.metadata['mcp']。"""
    manager = MCPBridgeManager()
    configs = load_mcp_server_configs()
    for cfg in configs:
        manager.add_server(cfg)
    ext_ctx.metadata["mcp"] = manager
    if not configs:
        logger.info("MCP 扩展已启用，但未配置 MCP_SERVERS_CONFIG（当前 0 个外部 Server）。")
    return manager


async def startup(ext_ctx: ExtensionContext) -> None:
    """扩展异步启动钩子：连接已配置的 MCP Server 并完成工具发现与 RBAC 桥接注册。"""
    manager = ext_ctx.metadata.get("mcp")
    if isinstance(manager, MCPBridgeManager):
        await manager.connect_and_register(ext_ctx.registry)


async def shutdown(ext_ctx: ExtensionContext) -> None:
    """扩展异步清理钩子：注销桥接工具并安全关闭 MCP 连接。"""
    manager = ext_ctx.metadata.get("mcp")
    if isinstance(manager, MCPBridgeManager):
        await manager.disconnect_and_unregister(ext_ctx.registry)


__all__ = [
    "EXTENSION_NAME",
    "EXTENSION_VERSION",
    "BaseMCPTransport",
    "InMemoryMCPTransport",
    "MCPBridgeManager",
    "MCPDependencyError",
    "MCPServerConfig",
    "MCPToolDefinition",
    "SDKMCPTransport",
    "load_mcp_server_configs",
    "setup",
    "shutdown",
    "startup",
]
