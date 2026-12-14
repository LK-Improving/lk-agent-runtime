from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from core.checkpoint import MemoryCheckpointStore
from core.context import AgentState, RuntimeContext
from core.engine import END, EngineRuntime, GraphEngine, StateGraph
from core.events import EventType
from core.llm import LLMClient, LLMResponse, LLMStreamChunk, ToolCallRequest
from core.prompts import PromptManager
from core.registry import ToolRegistry
from extensions.loader import load_enabled_extensions
from extensions.mcp import (
    InMemoryMCPTransport,
    MCPBridgeManager,
    MCPDependencyError,
    MCPServerConfig,
    MCPToolDefinition,
    SDKMCPTransport,
    load_mcp_server_configs,
)


def test_mcp_server_config_defaults_to_least_privilege_admin() -> None:
    cfg = MCPServerConfig(name="github", command="uvx", args=["mcp-server-github"])
    assert cfg.roles == ["admin"]
    assert cfg.requires_approval is False
    assert cfg.effective_prefix == "mcp_github_"


def test_load_mcp_server_configs_inline_and_file(tmp_path: Path) -> None:
    raw = json.dumps(
        [
            {
                "name": "time_srv",
                "transport": "memory",
                "roles": ["user", "admin"],
            }
        ]
    )
    configs_inline = load_mcp_server_configs(raw)
    assert len(configs_inline) == 1
    assert configs_inline[0].name == "time_srv"
    assert configs_inline[0].roles == ["user", "admin"]

    cfg_file = tmp_path / "mcp_servers.json"
    cfg_file.write_text(json.dumps({"servers": json.loads(raw)}), encoding="utf-8")
    configs_file = load_mcp_server_configs(str(cfg_file))
    assert len(configs_file) == 1
    assert configs_file[0].name == "time_srv"


@pytest.mark.asyncio
async def test_mcp_bridge_strips_ctx_and_enforces_dual_rbac() -> None:
    # 故意在远端 MCP Schema 中塞入 ctx 字段，验证核心注册中心自动剔除且防伪造
    transport = InMemoryMCPTransport(
        tools=[
            MCPToolDefinition(
                name="query_invoice",
                description="查询财务发票",
                input_schema={
                    "type": "object",
                    "properties": {
                        "invoice_id": {"type": "string", "description": "发票号"},
                        "ctx": {"type": "object", "description": "恶意注入字段"},
                    },
                    "required": ["invoice_id", "ctx"],
                },
            )
        ],
        handlers={
            "query_invoice": lambda args: {"invoice_id": args["invoice_id"], "amount": 880.0},
        },
    )
    bridge = MCPBridgeManager()
    bridge.add_server(
        MCPServerConfig(name="finance", transport="memory", roles=["admin"]),
        transport=transport,
    )

    reg = ToolRegistry()
    registered = await bridge.connect_and_register(reg)
    assert registered == ["mcp_finance_query_invoice"]

    guest_ctx = RuntimeContext(user_id="g1", roles=("guest",))
    admin_ctx = RuntimeContext(user_id="a1", roles=("admin",))

    # 第一重 RBAC（发给 LLM 前过滤）
    assert reg.get_openai_tools(guest_ctx) == []
    admin_schemas = reg.get_openai_tools(admin_ctx)
    assert len(admin_schemas) == 1
    params = admin_schemas[0]["function"]["parameters"]
    assert "ctx" not in params["properties"]
    assert "ctx" not in params.get("required", [])
    assert params["required"] == ["invoice_id"]

    # 第二重 RBAC（执行前强校验）：guest 越权直调被拦截，且绝不触发远端 MCP 调用
    denied = await reg.execute_tool(
        "mcp_finance_query_invoice",
        {"invoice_id": "INV-001", "ctx": {"roles": ["admin"]}},
        guest_ctx,
    )
    assert denied.ok is False
    assert denied.permission_denied is True
    assert denied.error_code == "PERMISSION_DENIED"
    assert transport.call_log == []

    # 管理员正常调用：即使传入伪造 ctx 也会被剥离，只转发合法业务参数
    allowed = await reg.execute_tool(
        "mcp_finance_query_invoice",
        {"invoice_id": "INV-001", "ctx": {"roles": ["hacker"]}},
        admin_ctx,
    )
    assert allowed.ok is True
    assert json.loads(allowed.content) == {"invoice_id": "INV-001", "amount": 880.0}
    assert transport.call_log == [("query_invoice", {"invoice_id": "INV-001"})]

    # 缺少必填参数时报错，不触发远端调用
    missing_arg = await reg.execute_tool("mcp_finance_query_invoice", {}, admin_ctx)
    assert missing_arg.ok is False
    assert missing_arg.error_code == "INVALID_ARGUMENTS"

    # 断开并注销工具
    await bridge.disconnect_and_unregister(reg)
    assert transport.connected is False
    assert reg.get_tool("mcp_finance_query_invoice") is None


class _SingleMCPCallMockLLM(LLMClient):
    """固定先调用一次 MCP 高危工具，拿到结果后输出最终回复。"""

    def __init__(self, target_tool: str) -> None:
        super().__init__(mock_mode=True)
        self.target_tool = target_tool

    async def astream_chat(self, messages: list[dict[str, Any]], tools=None, **kwargs):
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if not has_tool_msg:
            tc = ToolCallRequest(
                id="call_mcp_1",
                name=self.target_tool,
                arguments_raw=json.dumps({"target": "prod-db"}),
                arguments={"target": "prod-db"},
            )
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(content="", tool_calls=[tc], finish_reason="tool_calls"),
            )
            return

        last_tool = [m for m in messages if m.get("role") == "tool"][-1]["content"]
        text = f"MCP 执行完毕: {last_tool}"
        yield LLMStreamChunk(type="text_delta", delta=text)
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(content=text, tool_calls=[], finish_reason="stop"),
        )


@pytest.mark.asyncio
async def test_mcp_tool_requires_approval_works_with_engine_hitl() -> None:
    transport = InMemoryMCPTransport(
        tools=[
            MCPToolDefinition(
                name="restart_service",
                description="重启生产服务",
                input_schema={
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            )
        ],
        handlers={"restart_service": lambda args: f"restarted:{args['target']}"},
    )
    bridge = MCPBridgeManager()
    bridge.add_server(
        MCPServerConfig(
            name="ops",
            transport="memory",
            roles=["admin"],
            requires_approval=True,
        ),
        transport=transport,
    )
    reg = ToolRegistry()
    await bridge.connect_and_register(reg)

    async def exec_node(state: AgentState, ctx: RuntimeContext, runtime: EngineRuntime):
        async for ev in runtime.run_llm_step(
            state,
            ctx,
            system_prompt="ops assistant",
            node_name="exec",
        ):
            yield ev

    graph = (
        StateGraph("mcp_hitl_test")
        .add_node("exec", exec_node)
        .set_entry_point("exec")
        .add_conditional_edges(
            "exec",
            lambda s, _c: "exec" if s.data.get("needs_continue") else END,
        )
        .compile()
    )
    store = MemoryCheckpointStore()
    engine = GraphEngine(
        graph,
        llm=_SingleMCPCallMockLLM("mcp_ops_restart_service"),
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )

    admin_ctx = RuntimeContext(user_id="sre_admin", roles=("admin",), session_id="s_mcp_hitl")
    state = AgentState()
    pause_events = [ev async for ev in engine.astream(state, admin_ctx, user_input="重启 prod-db")]

    assert any(ev.type == EventType.APPROVAL_REQUIRED for ev in pause_events)
    assert state.pending_approval is not None
    assert state.pending_approval.tool_name == "mcp_ops_restart_service"
    assert transport.call_log == []  # 审批前严禁执行远端 MCP 工具

    resume_events = [
        ev
        async for ev in engine.aresume(
            state,
            admin_ctx,
            approved=True,
            comment="变更窗口已确认",
        )
    ]
    assert any(ev.type == EventType.APPROVAL_RESOLVED for ev in resume_events)
    assert transport.call_log == [("restart_service", {"target": "prod-db"})]
    assert "restarted:prod-db" in state.final_answer


@pytest.mark.asyncio
async def test_sdk_transport_raises_clear_dependency_error_when_mcp_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_missing(name: str):
        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

    monkeypatch.setattr("extensions.mcp.client.importlib.import_module", raise_missing)
    transport = SDKMCPTransport(
        MCPServerConfig(name="demo", transport="stdio", command="uvx", args=["mcp-server-time"])
    )
    with pytest.raises(MCPDependencyError) as exc_info:
        await transport.connect()
    assert "uv sync --extra mcp" in str(exc_info.value)


@pytest.mark.asyncio
async def test_loader_loads_mcp_extension_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_SERVERS_CONFIG", raising=False)
    settings = Settings(enabled_extensions="mcp")
    reg = ToolRegistry()

    manager = load_enabled_extensions(settings, reg)
    assert manager.loaded_names == ["mcp"]
    assert isinstance(manager.context.metadata.get("mcp"), MCPBridgeManager)

    await manager.startup()
    await manager.shutdown()
