from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from config.settings import Settings
from core.checkpoint import MemoryCheckpointStore, SQLAlchemyCheckpointStore
from core.context import AgentState, RuntimeContext
from core.engine import END, EngineRuntime, GraphEngine, StateGraph
from core.events import AgentEvent, EventType
from core.llm import LLMClient, LLMResponse, LLMStreamChunk, ToolCallRequest
from core.prompts import PromptManager
from core.registry import ToolRegistry
from domain.mock_llm import sample_order_mock_handler
from server.app import create_app
from server.middleware import InMemorySessionCancelManager, InMemorySessionLockManager


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            frames.append((event_name, json.loads(data_line)))
    return frames


def _build_generic_two_node_graph():
    async def router_node(state: AgentState, ctx: RuntimeContext, _runtime: EngineRuntime):
        state.data["routed"] = True
        yield AgentEvent(
            type=EventType.THINKING,
            data={"content": "routing"},
            trace_id=ctx.trace_id,
            session_id=ctx.session_id,
            node="router",
        )

    async def worker_node(state: AgentState, ctx: RuntimeContext, runtime: EngineRuntime):
        async for ev in runtime.run_llm_step(
            state,
            ctx,
            system_prompt="You are a generic assistant.",
            node_name="worker",
        ):
            yield ev

    return (
        StateGraph("generic_pause_test_graph")
        .add_node("router", router_node)
        .add_node("worker", worker_node)
        .set_entry_point("router")
        .add_edge("router", "worker")
        .add_conditional_edges(
            "worker",
            lambda s, _c: "worker" if s.data.get("needs_continue") else END,
        )
        .compile()
    )


class _ToolThenChunkedTextLLM(LLMClient):
    """通用测试桩：先调用 1 次工具，拿到结果后缓慢分块流式吐字；支持直接续跑与带补充文案续跑。"""

    def __init__(
        self,
        *,
        tool_name: str = "fetch_data",
        chunks: list[str] | None = None,
        chunk_delay: float = 0.05,
        on_first_chunk_emitted: asyncio.Event | None = None,
    ) -> None:
        super().__init__(mock_mode=True)
        self.tool_name = tool_name
        self.chunks = chunks or ["【前半段A】", "【前半段B】", "【后半段C】", "【后半段D】"]
        self.chunk_delay = chunk_delay
        self.on_first_chunk_emitted = on_first_chunk_emitted
        self.llm_call_count = 0

    async def astream_chat(self, messages: list[dict[str, Any]], tools=None, **kwargs):
        _ = tools, kwargs
        self.llm_call_count += 1
        has_tool_result = any(
            m.get("role") == "tool" and m.get("name") == self.tool_name for m in messages
        )
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        # 若尚未调用过工具，则发起工具调用（续跑时因历史已有 tool 结果，绝不会重复调用）
        if not has_tool_result:
            tc = ToolCallRequest(
                id="call_fetch_1",
                name=self.tool_name,
                arguments_raw=json.dumps({"key": "alpha"}),
                arguments={"key": "alpha"},
            )
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(content="", tool_calls=[tc], finish_reason="tool_calls"),
            )
            return

        # 场景 A：直接续跑（引擎附加接续指令）
        if "请紧接上一条已暂停的未完成回复" in last_user:
            cont = "【直接续写完成】"
            yield LLMStreamChunk(type="text_delta", delta=cont)
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(content=cont, tool_calls=[], finish_reason="stop"),
            )
            return

        # 场景 B：暂停后带补充要求续跑
        if "补充要求" in last_user:
            reply = f"【已融合补充要求:{last_user}】复用历史工具结果完成生成。"
            yield LLMStreamChunk(type="text_delta", delta=reply)
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(content=reply, tool_calls=[], finish_reason="stop"),
            )
            return

        # 初次生成：按块输出，供测试在半截触发暂停
        full: list[str] = []
        for idx, piece in enumerate(self.chunks):
            full.append(piece)
            yield LLMStreamChunk(type="text_delta", delta=piece)
            if idx == 0 and self.on_first_chunk_emitted is not None:
                self.on_first_chunk_emitted.set()
            await asyncio.sleep(self.chunk_delay)

        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(content="".join(full), tool_calls=[], finish_reason="stop"),
        )


@pytest.mark.asyncio
async def test_step_level_checkpoints_on_node_and_tool_result(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'step_ckpts.db').as_posix()}"
    store = SQLAlchemyCheckpointStore(db_url)
    await store.initialize(auto_create_tables=True)

    reg = ToolRegistry()
    calls: list[str] = []

    @reg.register_tool(name="fetch_data", roles=["guest", "user", "admin"])
    def fetch_data(ctx: RuntimeContext, key: str) -> dict[str, Any]:
        calls.append(key)
        return {"key": key, "value": 42, "by": ctx.user_id}

    llm = _ToolThenChunkedTextLLM(chunk_delay=0.0)
    engine = GraphEngine(
        _build_generic_two_node_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )

    ctx = RuntimeContext(user_id="u1", roles=("guest",), session_id="s_step_ckpt")
    state = AgentState()
    events = [ev async for ev in engine.astream(state, ctx, user_input="run task")]

    # 验证存在 tool_result 触发与 node_transition 触发的步级 running Checkpoint，且最新为 completed
    history = await store.list_checkpoints("s_step_ckpt", limit=20)
    triggers = [rec.metadata.get("checkpoint_trigger") for rec in history]
    statuses = [rec.status for rec in history]

    assert "node_transition" in triggers
    assert "tool_result" in triggers
    assert "running" in statuses
    assert history[0].status == "completed"
    assert calls == ["alpha"]
    assert any(ev.type == EventType.TOOL_RESULT and ev.data.get("checkpoint_id") for ev in events)

    await store.close()


@pytest.mark.asyncio
async def test_engine_pause_mid_stream_and_direct_resume_without_repeating_tool() -> None:
    store = MemoryCheckpointStore()
    reg = ToolRegistry()
    tool_calls_counter: list[str] = []

    @reg.register_tool(name="fetch_data", roles=["guest", "user", "admin"])
    def fetch_data(ctx: RuntimeContext, key: str) -> dict[str, Any]:
        _ = ctx
        tool_calls_counter.append(key)
        return {"key": key, "status": "ok"}

    llm = _ToolThenChunkedTextLLM(chunk_delay=0.02)
    engine = GraphEngine(
        _build_generic_two_node_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )

    ctx = RuntimeContext(user_id="u1", roles=("guest",), session_id="s_pause_direct")
    state = AgentState()
    cancel_event = asyncio.Event()

    # 1. 收到第一块半截文本后立即触发取消信号
    pause_events: list[AgentEvent] = []
    async for ev in engine.astream(
        state,
        ctx,
        user_input="执行任务",
        cancel_event=cancel_event,
    ):
        pause_events.append(ev)
        if ev.type == EventType.TEXT_DELTA:
            cancel_event.set()

    assert any(ev.type == EventType.RUN_PAUSED for ev in pause_events)
    assert pause_events[-1].type == EventType.RUN_END
    assert pause_events[-1].data["status"] == "paused"
    assert tool_calls_counter == ["alpha"]

    latest = await store.get_latest_checkpoint("s_pause_direct")
    assert latest is not None
    assert latest.status == "paused"
    assert latest.state.paused_state is not None
    assert latest.state.paused_state.partial_text == "【前半段A】"
    assert latest.state.messages[-1] == {"role": "assistant", "content": "【前半段A】"}

    # 2. 直接续跑（不传新文案）：从持久化的 Checkpoint 恢复，不重复调用已完成工具
    resumed_state = latest.state
    resume_events = [
        ev async for ev in engine.aresume_paused(resumed_state, ctx, user_input=None)
    ]

    assert resume_events[-1].type == EventType.RUN_END
    assert resume_events[-1].data["status"] == "completed"
    # 关键断言：已完成工具绝不重复执行
    assert tool_calls_counter == ["alpha"]
    # 半截文本与续写文本已无缝合并到最终 assistant 消息、state.final_answer 及 run_end.final_answer 中
    assert resumed_state.messages[-1]["role"] == "assistant"
    assert resumed_state.messages[-1]["content"] == "【前半段A】【直接续写完成】"
    assert resumed_state.final_answer == "【前半段A】【直接续写完成】"
    assert resume_events[-1].data["final_answer"] == "【前半段A】【直接续写完成】"

    final_ckpt = await store.get_latest_checkpoint("s_pause_direct")
    assert final_ckpt is not None
    assert final_ckpt.status == "completed"
    assert final_ckpt.state.final_answer == "【前半段A】【直接续写完成】"


@pytest.mark.asyncio
async def test_engine_pause_between_multi_tool_calls_resumes_only_remaining_tool() -> None:
    store = MemoryCheckpointStore()
    reg = ToolRegistry()
    executed: list[str] = []

    @reg.register_tool(name="step_one", roles=["guest", "user", "admin"])
    def step_one(ctx: RuntimeContext) -> str:
        _ = ctx
        executed.append("step_one")
        return "result_1"

    @reg.register_tool(name="step_two", roles=["guest", "user", "admin"])
    def step_two(ctx: RuntimeContext) -> str:
        _ = ctx
        executed.append("step_two")
        return "result_2"

    class _TwoToolsLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__(mock_mode=True)

        async def astream_chat(self, messages: list[dict[str, Any]], tools=None, **kwargs):
            _ = tools, kwargs
            tool_names = [m.get("name") for m in messages if m.get("role") == "tool"]
            if not tool_names:
                tcs = [
                    ToolCallRequest(id="tc_1", name="step_one", arguments_raw="{}", arguments={}),
                    ToolCallRequest(id="tc_2", name="step_two", arguments_raw="{}", arguments={}),
                ]
                yield LLMStreamChunk(
                    type="done",
                    response=LLMResponse(content="", tool_calls=tcs, finish_reason="tool_calls"),
                )
                return
            reply = f"已完成工具: {','.join(str(n) for n in tool_names)}"
            yield LLMStreamChunk(type="text_delta", delta=reply)
            yield LLMStreamChunk(
                type="done",
                response=LLMResponse(content=reply, tool_calls=[], finish_reason="stop"),
            )

    engine = GraphEngine(
        _build_generic_two_node_graph(),
        llm=_TwoToolsLLM(),
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )
    ctx = RuntimeContext(user_id="u1", roles=("guest",), session_id="s_multi_tool_pause")
    state = AgentState()
    cancel_event = asyncio.Event()

    # 工具 1 返回 TOOL_RESULT 后立即触发暂停 -> 工具 2 不应执行
    async for ev in engine.astream(state, ctx, user_input="两步任务", cancel_event=cancel_event):
        if ev.type == EventType.TOOL_RESULT and ev.data.get("tool_name") == "step_one":
            cancel_event.set()

    assert executed == ["step_one"]
    latest = await store.get_latest_checkpoint("s_multi_tool_pause")
    assert latest is not None
    assert latest.status == "paused"
    assert latest.state.paused_state is not None
    assert len(latest.state.paused_state.remaining_tool_calls) == 1
    assert latest.state.paused_state.remaining_tool_calls[0]["name"] == "step_two"

    # 直接续跑：只补跑 step_two，绝不重跑 step_one
    resumed_state = latest.state
    resume_events = [ev async for ev in engine.aresume_paused(resumed_state, ctx)]
    assert resume_events[-1].data["status"] == "completed"
    assert executed == ["step_one", "step_two"]
    assert "step_one,step_two" in resumed_state.final_answer


@pytest.mark.asyncio
async def test_engine_client_disconnect_cancelled_error_persists_paused_checkpoint() -> None:
    store = MemoryCheckpointStore()
    reg = ToolRegistry()

    @reg.register_tool(name="fetch_data", roles=["guest", "user", "admin"])
    def fetch_data(ctx: RuntimeContext, key: str) -> str:
        _ = ctx
        return f"val:{key}"

    llm = _ToolThenChunkedTextLLM(chunk_delay=0.2)
    engine = GraphEngine(
        _build_generic_two_node_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )
    ctx = RuntimeContext(user_id="u1", roles=("guest",), session_id="s_disconnect")
    state = AgentState()
    got_chunk = asyncio.Event()

    async def _consumer() -> None:
        async for ev in engine.astream(state, ctx, user_input="开始流式输出"):
            if ev.type == EventType.TEXT_DELTA:
                got_chunk.set()

    task = asyncio.create_task(_consumer())
    await asyncio.wait_for(got_chunk.wait(), timeout=2.0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    latest = await store.get_latest_checkpoint("s_disconnect")
    assert latest is not None
    assert latest.status == "paused"
    assert latest.state.paused_state is not None
    assert latest.state.paused_state.reason == "client_disconnected"
    assert "【前半段A】" in latest.state.paused_state.partial_text


@pytest.mark.asyncio
async def test_server_cancel_releases_lock_and_supports_direct_and_supplement_resume(
    jwt_settings: Settings, sign_token: Callable[..., str]
) -> None:
    store = MemoryCheckpointStore()
    lock_manager = InMemorySessionLockManager()
    cancel_manager = InMemorySessionCancelManager()

    reg = ToolRegistry()
    tool_invocations: list[str] = []

    @reg.register_tool(name="fetch_data", roles=["guest", "user", "admin"])
    def fetch_data(ctx: RuntimeContext, key: str) -> dict[str, Any]:
        _ = ctx
        tool_invocations.append(key)
        return {"key": key, "value": "cached_result"}

    first_chunk_ready = asyncio.Event()
    llm = _ToolThenChunkedTextLLM(
        chunk_delay=0.08,
        on_first_chunk_emitted=first_chunk_ready,
    )

    app = create_app(
        jwt_settings,
        checkpoint_store=store,
        lock_manager=lock_manager,
        cancel_manager=cancel_manager,
        llm_client=llm,
    )
    # 使用隔离的通用测试图与独立 ToolRegistry，避免依赖任何业务域
    app.state.container.engine = GraphEngine(
        _build_generic_two_node_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": f"Bearer {sign_token()}"},
        ) as client,
    ):
        # 1. 启动流式 /api/v1/chat，等待开始吐字并持锁
        sid = "sess_http_pause_1"

        async def _run_initial_sse() -> httpx.Response:
            return await client.post(
                "/api/v1/chat",
                json={"session_id": sid, "message": "开始生成长内容"},
            )

        sse_task = asyncio.create_task(_run_initial_sse())
        await asyncio.wait_for(first_chunk_ready.wait(), timeout=2.0)

        # 1a. 在途期间同 session 并发写请求必须返回 409 Conflict
        assert sid in lock_manager.active_sessions()
        conflict_resp = await client.post(
            "/api/v1/chat",
            json={"session_id": sid, "message": "并发冲突请求"},
        )
        assert conflict_resp.status_code == 409
        assert conflict_resp.json()["error"] == "SESSION_CONCURRENT_CONFLICT"

        # 锁定实际写入的正文会话，不能让另一请求头或查询参数覆盖它。
        for headers in ({"X-Session-Id": "other"}, {}):
            conflict = await client.post(
                "/api/v1/chat/sync?session_id=other",
                headers=headers,
                json={"session_id": sid, "message": "并发冲突请求"},
            )
            assert conflict.status_code == 409

        # 1b. 显式调用 POST /api/v1/sessions/{sid}/cancel 不受写锁阻塞，立即触发中断
        cancel_resp = await client.post(f"/api/v1/sessions/{sid}/cancel")
        assert cancel_resp.status_code == 200
        cancel_body = cancel_resp.json()
        assert cancel_body["cancelled"] is True
        assert cancel_body["status"] == "cancelling"

        # 等待原 SSE 流优雅收尾
        sse_resp = await asyncio.wait_for(sse_task, timeout=3.0)
        assert sse_resp.status_code == 200
        frames = _parse_sse_frames(sse_resp.text)
        event_names = [name for name, _ in frames]
        assert "run_paused" in event_names
        assert frames[-1][0] == "run_end"
        assert frames[-1][1]["data"]["status"] == "paused"

        # 2. 关键断言：暂停收尾后 SessionLockManager 立即释放锁，会话状态为 paused
        assert lock_manager.active_sessions() == []
        assert cancel_manager.active_sessions() == []

        state_resp = await client.get(f"/api/v1/sessions/{sid}")
        assert state_resp.status_code == 200
        state_json = state_resp.json()
        assert state_json["status"] == "paused"
        assert state_json["state_summary"]["is_paused"] is True
        assert "【前半段A】" in state_json["state_summary"]["paused_partial_text"]

        # 2a. 幂等再次调用 /cancel，返回 cancelled=False 且状态仍为 paused
        idem_cancel = await client.post(f"/api/v1/sessions/{sid}/cancel")
        assert idem_cancel.status_code == 200
        assert idem_cancel.json()["cancelled"] is False
        assert idem_cancel.json()["status"] == "paused"

        # 3. 直接续跑：不传 message + resume_paused=true -> 成功获取锁、不重调工具、完成生成并释放锁
        resume_direct_resp = await client.post(
            "/api/v1/chat",
            json={"session_id": sid, "resume_paused": True},
        )
        assert resume_direct_resp.status_code == 200
        assert resume_direct_resp.headers.get("x-session-lock") == "acquired"
        direct_frames = _parse_sse_frames(resume_direct_resp.text)
        assert direct_frames[-1][0] == "run_end"
        assert direct_frames[-1][1]["data"]["status"] == "completed"
        assert direct_frames[-1][1]["data"]["final_answer"] == "【前半段A】【直接续写完成】"
        assert tool_invocations == ["alpha"]  # 绝不重复调用已完成工具
        assert lock_manager.active_sessions() == []

        # 3a. 已 completed 的会话再次传 resume_paused=true 返回 409 SESSION_NOT_PAUSED
        not_paused_resp = await client.post(
            "/api/v1/chat",
            json={"session_id": sid, "resume_paused": True},
        )
        assert not_paused_resp.status_code == 409
        assert not_paused_resp.json()["detail"]["error"] == "SESSION_NOT_PAUSED"

        # 4. 第二组闭环：中途暂停 -> 携带补充文案续跑
        sid2 = "sess_http_pause_2"
        first_chunk_ready.clear()
        sse_task2 = asyncio.create_task(
            client.post(
                "/api/v1/chat",
                json={"session_id": sid2, "message": "开始第二轮任务"},
            )
        )
        await asyncio.wait_for(first_chunk_ready.wait(), timeout=2.0)
        cancel_resp2 = await client.post(f"/api/v1/sessions/{sid2}/cancel")
        assert cancel_resp2.status_code == 200
        await asyncio.wait_for(sse_task2, timeout=3.0)
        assert lock_manager.active_sessions() == []
        assert len(tool_invocations) == 2

        supplement_resp = await client.post(
            "/api/v1/chat/sync",
            json={
                "session_id": sid2,
                "resume_paused": True,
                "message": "补充要求：输出精简版本",
            },
        )
        assert supplement_resp.status_code == 200
        sup_data = supplement_resp.json()
        assert sup_data["status"] == "completed"
        assert "补充要求：输出精简版本" in sup_data["answer"]
        assert len(tool_invocations) == 2  # 复用已完成工具，未重复调用
        assert lock_manager.active_sessions() == []

        # 5. 边界校验：普通对话空 message 返回 422；未知 session 取消返回 404
        empty_msg_resp = await client.post("/api/v1/chat", json={"message": "   "})
        assert empty_msg_resp.status_code == 422

        unknown_cancel = await client.post("/api/v1/sessions/sess_nonexistent/cancel")
        assert unknown_cancel.status_code == 404
        assert unknown_cancel.json()["detail"]["error"] == "SESSION_NOT_FOUND"


@pytest.mark.asyncio
async def test_pluggable_mock_handler_and_default_order_mock_compat() -> None:
    """验证可注入 handler、裸 Mock 的通用流式协议，以及领域订单 Mock 的兼容行为。"""
    seen_messages: list[list[dict[str, Any]]] = []

    async def custom_mock_handler(
        messages: list[dict[str, Any]],
        _tools: list[dict[str, Any]] | None,
    ) -> AsyncIterator[LLMStreamChunk]:
        seen_messages.append(messages)
        async for chunk in LLMClient.stream_text_chunks(
            "custom-mock-reply",
            chunk_size=6,
            delay=0.0,
        ):
            yield chunk

    custom_llm = LLMClient(mock_mode=True, mock_handler=custom_mock_handler)
    custom_deltas: list[str] = []
    custom_done: LLMResponse | None = None
    async for chunk in custom_llm.astream_chat([{"role": "user", "content": "ping"}]):
        if chunk.type == "text_delta":
            custom_deltas.append(chunk.delta)
        elif chunk.type == "done":
            custom_done = chunk.response

    assert len(seen_messages) == 1
    assert "".join(custom_deltas) == "custom-mock-reply"
    assert custom_done is not None
    assert custom_done.content == "custom-mock-reply"

    bare_llm = LLMClient(mock_mode=True)
    bare_chunks: list[LLMStreamChunk] = []
    async for chunk in bare_llm.astream_chat(
        [{"role": "user", "content": "查订单 ORD-1001"}],
        tools=[{"type": "function", "function": {"name": "lookup_order"}}],
    ):
        bare_chunks.append(chunk)
    bare_deltas = [chunk.delta for chunk in bare_chunks if chunk.type == "text_delta"]
    bare_done = bare_chunks[-1]
    assert bare_deltas
    assert bare_done.type == "done"
    assert bare_done.response is not None
    assert bare_done.response.tool_calls == []
    assert bare_done.response.content == "".join(bare_deltas)

    domain_llm = LLMClient(mock_mode=True, mock_handler=sample_order_mock_handler)
    order_resp = await domain_llm.achat(
        [{"role": "user", "content": "查订单 ORD-1001"}],
        tools=[{"type": "function", "function": {"name": "lookup_order"}}],
    )
    assert len(order_resp.tool_calls) == 1
    assert order_resp.tool_calls[0].name == "lookup_order"
    assert order_resp.tool_calls[0].arguments == {"order_id": "ORD-1001"}

    resume_resp = await domain_llm.achat(
        [{"role": "user", "content": "请紧接上一条已暂停的未完成回复继续输出剩余内容"}]
    )
    assert "[Mock 续跑完成]" in resume_resp.content
