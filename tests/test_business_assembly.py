from __future__ import annotations

import inspect
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

import cli
from config.settings import Settings
from core.context import AgentState, RuntimeContext
from core.engine import END, EngineRuntime, StateGraph
from core.events import AgentEvent, EventType
from core.llm import LLMClient, LLMResponse, LLMStreamChunk
from core.registry import registry
from domain.bootstrap import BusinessAssembly, build_business_assembly
from domain.mock_llm import sample_order_mock_handler
from server.app import create_app

GRAPH_NAME = "custom_business_agent"
MARKER = "custom-business-executed"


async def _custom_reply(
    state: AgentState,
    ctx: RuntimeContext,
    _runtime: EngineRuntime,
) -> AsyncIterator[AgentEvent]:
    state.final_answer = MARKER
    state.add_assistant_message(MARKER)
    yield AgentEvent(
        type=EventType.TEXT_DELTA,
        data={"delta": MARKER},
        trace_id=ctx.trace_id,
        session_id=ctx.session_id,
        node="custom_reply",
    )
    yield AgentEvent(
        type=EventType.TEXT_DONE,
        data={"content": MARKER},
        trace_id=ctx.trace_id,
        session_id=ctx.session_id,
        node="custom_reply",
    )


def _custom_assembly(*, mock_mode: bool = False) -> BusinessAssembly:
    del mock_mode
    graph = (
        StateGraph(GRAPH_NAME)
        .add_node("custom_reply", _custom_reply)
        .set_entry_point("custom_reply")
        .add_edge("custom_reply", END)
        .compile()
    )
    return BusinessAssembly(
        graph=graph,
        fallback_prompt_name="custom_fallback",
        mock_handler=None,
    )


def test_default_assembly_keeps_sample_contract() -> None:
    plain = build_business_assembly(mock_mode=False)
    mocked = build_business_assembly(mock_mode=True)

    assert plain.graph.name == "sample_order_assistant"
    assert set(plain.graph.nodes) == {"intent_router", "agent_executor"}
    assert plain.fallback_prompt_name == "assistant"
    assert plain.mock_handler is None
    assert mocked.graph.name == "sample_order_assistant"
    assert mocked.fallback_prompt_name == "assistant"
    assert mocked.mock_handler is sample_order_mock_handler
    assert "lookup_order" not in inspect.getsource(LLMClient._stream_mock)
    assert "refund_order" not in inspect.getsource(LLMClient._stream_mock)


def test_sample_tool_registration_stays_idempotent() -> None:
    build_business_assembly()
    before = [item["name"] for item in registry.list_tools()]
    build_business_assembly()
    after = [item["name"] for item in registry.list_tools()]

    assert before == after
    assert before.count("lookup_order") == 1
    assert before.count("refund_order") == 1


def test_mock_mode_override_does_not_replace_external_client(jwt_settings: Settings) -> None:
    disabled = create_app(jwt_settings, mock_mode=False)
    assert disabled.state.container.llm.mock_mode is False
    assert disabled.state.container.llm._mock_handler is None
    assert disabled.state.container.engine.graph.name == "sample_order_assistant"

    inherited = create_app(jwt_settings)
    assert inherited.state.container.llm.mock_mode is True
    assert inherited.state.container.llm._mock_handler is sample_order_mock_handler

    forced = create_app(
        jwt_settings.model_copy(update={"llm_mock_mode": False}),
        mock_mode=True,
    )
    assert forced.state.container.llm.mock_mode is True
    assert forced.state.container.llm._mock_handler is sample_order_mock_handler

    async def external_handler(
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None,
    ) -> AsyncIterator[LLMStreamChunk]:
        del messages, tools
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(content="external-unused", model="mock-llm"),
        )

    external = LLMClient(mock_mode=True, mock_handler=external_handler)
    wrapped = create_app(jwt_settings, mock_mode=False, llm_client=external)
    assert wrapped.state.container.llm is external
    assert external.mock_mode is True
    assert external._mock_handler is external_handler
    assert wrapped.state.container.engine.fallback_prompt_name == "assistant"


@pytest.mark.asyncio
async def test_domain_mock_keeps_refund_privilege_and_fallback_scripts() -> None:
    llm = LLMClient(mock_mode=True, mock_handler=sample_order_mock_handler)
    hidden = await llm.achat(
        [{"role": "user", "content": "退款 ORD-1002"}],
        tools=[{"type": "function", "function": {"name": "lookup_order"}}],
    )
    assert hidden.tool_calls == []
    assert "第一重 RBAC" in hidden.content

    privilege = await llm.achat(
        [{"role": "user", "content": "强制退款 ORD-1002"}],
        tools=[{"type": "function", "function": {"name": "lookup_order"}}],
    )
    assert len(privilege.tool_calls) == 1
    assert privilege.tool_calls[0].name == "refund_order"
    assert privilege.tool_calls[0].arguments == {
        "order_id": "ORD-1002",
        "reason": "模拟越权/提示词注入测试",
    }

    summary = await llm.achat(
        [
            {"role": "system", "content": "已达到最大步数 max_steps，禁止调用任何工具"},
            {"role": "user", "content": "继续"},
        ],
    )
    assert summary.tool_calls == []
    assert "tools=None" in summary.content


@pytest.mark.asyncio
async def test_server_executes_replaced_business_graph(
    jwt_settings: Settings,
    sign_token: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    def factory(*, mock_mode: bool = False) -> BusinessAssembly:
        calls.append(mock_mode)
        return _custom_assembly(mock_mode=mock_mode)

    monkeypatch.setattr(sys.modules["server.app"], "build_business_assembly", factory)
    app = create_app(jwt_settings, mock_mode=False)
    assert calls == [False]
    assert app.state.container.llm.mock_mode is False
    assert app.state.container.llm._mock_handler is None
    assert app.state.container.engine.graph.name == GRAPH_NAME
    assert app.state.container.engine.fallback_prompt_name == "custom_fallback"

    headers = {"Authorization": f"Bearer {sign_token()}"}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        response = await client.post(
            "/api/v1/chat/sync",
            headers=headers,
            json={"message": "hello"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["answer"] == MARKER
    saved = await app.state.container.checkpoint_store.get_latest_checkpoint(body["session_id"])
    assert saved is not None
    assert saved.graph_name == GRAPH_NAME
    assert saved.state.final_answer == MARKER


def _isolated_cli_settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_mock_mode=False,
        tracing_enabled=False,
        enabled_extensions="fakeext",
        app_env="test",
        checkpoint_backend="memory",
    )


async def _run_cli(
    monkeypatch: pytest.MonkeyPatch,
    script: list[str],
    calls: list[bool],
    shutdowns: list[str],
    *,
    error: Exception | None = None,
) -> None:
    def factory(*, mock_mode: bool = False) -> BusinessAssembly:
        calls.append(mock_mode)
        return _custom_assembly(mock_mode=mock_mode)

    class _Manager:
        def __init__(self) -> None:
            self.context = type(
                "ExtensionContext",
                (),
                {"before_run_hooks": [], "after_run_hooks": []},
            )()

        async def startup(self) -> None:
            return None

        async def shutdown(self) -> None:
            shutdowns.append("shutdown")

    pending = list(script)

    def fake_input(_prompt: str = "") -> str:
        if pending:
            return pending.pop(0)
        if error is not None:
            raise error
        raise EOFError

    monkeypatch.setattr(cli, "build_business_assembly", factory)
    monkeypatch.setattr(cli, "get_settings", _isolated_cli_settings)
    monkeypatch.setattr(
        "extensions.loader.load_enabled_extensions",
        lambda *_args, **_kwargs: _Manager(),
    )
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("sys.argv", ["cli.py"])
    await cli.main()


@pytest.mark.asyncio
async def test_cli_executes_replaced_business_graph(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[bool] = []
    shutdowns: list[str] = []
    await _run_cli(monkeypatch, ["hello custom"], calls, shutdowns)
    output = capsys.readouterr().out
    assert calls == [False]
    assert shutdowns == ["shutdown"]
    assert f"graph={GRAPH_NAME}" in output
    assert MARKER in output


@pytest.mark.asyncio
async def test_cli_shutdown_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    shutdowns: list[str] = []
    await _run_cli(monkeypatch, ["/exit"], calls, shutdowns)
    assert calls == [False]
    assert shutdowns == ["shutdown"]


@pytest.mark.asyncio
async def test_cli_shutdown_when_loop_raises(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[bool] = []
    shutdowns: list[str] = []
    with pytest.raises(RuntimeError, match="cli-loop-boom"):
        await _run_cli(
            monkeypatch,
            ["hello custom"],
            calls,
            shutdowns,
            error=RuntimeError("cli-loop-boom"),
        )
    output = capsys.readouterr().out
    assert calls == [False]
    assert shutdowns == ["shutdown"]
    assert f"graph={GRAPH_NAME}" in output
    assert MARKER in output


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_importing_bootstrap_does_not_register_sample_business() -> None:
    result = _run_isolated(
        "\n".join(
            [
                "import sys",
                "import domain.bootstrap",
                "from core.registry import registry",
                "names = [item['name'] for item in registry.list_tools()]",
                "assert 'lookup_order' not in names, names",
                "assert 'refund_order' not in names, names",
                "assert 'domain.graphs' not in sys.modules",
                "assert 'domain.graphs.sample_graph' not in sys.modules",
                "assert 'domain.tools.sample_tools' not in sys.modules",
            ]
        )
    )
    assert result.returncode == 0, result.stderr


def test_default_assembly_registers_sample_tools_once() -> None:
    result = _run_isolated(
        "\n".join(
            [
                "import domain.bootstrap",
                "from core.registry import registry",
                "from domain.mock_llm import sample_order_mock_handler",
                "first = domain.bootstrap.build_business_assembly(mock_mode=False)",
                "second = domain.bootstrap.build_business_assembly(mock_mode=True)",
                "names = [item['name'] for item in registry.list_tools()]",
                "assert names.count('lookup_order') == 1, names",
                "assert names.count('refund_order') == 1, names",
                "assert first.graph.name == 'sample_order_assistant'",
                "assert set(first.graph.nodes) == {'intent_router', 'agent_executor'}",
                "assert second.graph.name == first.graph.name",
                "assert first.mock_handler is None",
                "assert second.mock_handler is sample_order_mock_handler",
            ]
        )
    )
    assert result.returncode == 0, result.stderr
