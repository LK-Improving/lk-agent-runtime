from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from core.checkpoint import BaseCheckpointStore, MemoryCheckpointStore, SQLAlchemyCheckpointStore
from core.context import AgentState, RuntimeContext
from core.engine import END, EngineRuntime, GraphEngine, StateGraph
from core.events import AgentEvent, EventType
from core.llm import LLMClient, LLMResponse, LLMStreamChunk, ToolCallRequest
from core.prompts import PromptManager
from core.registry import ToolRegistry


@pytest.fixture(params=["memory", "sqlite", "sqlite_memory"])
async def store(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[BaseCheckpointStore]:
    if request.param == "memory":
        backend = MemoryCheckpointStore()
    elif request.param == "sqlite_memory":
        backend = SQLAlchemyCheckpointStore("sqlite+aiosqlite:///:memory:")
    else:
        backend = SQLAlchemyCheckpointStore(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await backend.initialize(auto_create_tables=True)
    try:
        yield backend
    finally:
        await backend.close()


def make_engine(
    store: BaseCheckpointStore | None,
    registry: ToolRegistry,
    *,
    follow_up: bool = False,
    allowed_tools: list[str] | None = None,
    graph_tools: list[str] | None = None,
) -> GraphEngine:
    async def mock(messages, tools):
        calls = (
            []
            if any(m["role"] == "tool" for m in messages)
            else [ToolCallRequest(id="write-1", name="write", arguments_raw="{}", arguments={})]
        )
        if calls and follow_up:
            calls.append(
                ToolCallRequest(id="next", name="finish", arguments_raw="{}", arguments={})
            )
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(
                content="" if calls else "done",
                tool_calls=calls,
                finish_reason="tool_calls" if calls else "stop",
            ),
        )

    async def step(state: AgentState, ctx: RuntimeContext, runtime: EngineRuntime):
        async for event in runtime.run_llm_step(
            state, ctx, system_prompt="test", node_name="step", allowed_tools=allowed_tools
        ):
            yield event

    graph = StateGraph().add_node("step", step, allowed_tools=graph_tools).set_entry_point("step")
    graph.add_conditional_edges(
        "step", lambda s, _: "step" if s.data.get("needs_continue") else END
    )
    return GraphEngine(
        graph.compile(),
        llm=LLMClient(mock_mode=True, mock_handler=mock),
        registry=registry,
        prompts=PromptManager("domain/prompts"),
        checkpoint_store=store,
    )


async def collect(events: AsyncIterator[AgentEvent]) -> list[AgentEvent]:
    return [event async for event in events]


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize(
    ("step_tools", "graph_tools", "allowed"),
    [
        (None, None, None),
        ([], None, []),
        (["finish"], None, ["finish"]),
        (None, [], []),
        (["finish"], ["write", "finish"], ["finish"]),
        (["write", "finish"], ["finish"], ["finish"]),
        ([], ["write", "finish"], []),
        (["write", "finish"], [], []),
        (["finish"], ["write"], []),
    ],
)
async def test_node_tool_batch(step_tools, graph_tools, allowed, approval):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(requires_approval=approval)
    async def write() -> str:
        calls.append("write")
        return "ok"

    @registry.register_tool()
    async def finish() -> str:
        calls.append("finish")
        return "done"

    engine = make_engine(
        None, registry, follow_up=True, allowed_tools=step_tools, graph_tools=graph_tools
    )
    state = AgentState()
    ctx = RuntimeContext(user_id="u", roles=("user",))
    events = await collect(engine.astream(state, ctx, "go"))
    if approval and allowed is None:
        assert state.pending_approval and not calls
        events += await collect(engine.aresume(state, ctx, approved=True))
    else:
        assert not state.pending_approval
        assert not any(e.type == EventType.APPROVAL_REQUIRED for e in events)
    assert calls == (["write", "finish"] if allowed is None else allowed)
    results = [e.data for e in events if e.type == EventType.TOOL_RESULT]
    assert [(r["tool_call_id"], r["error_code"]) for r in results] == [
        ("write-1", None if allowed is None else "TOOL_NOT_ALLOWED"),
        ("next", "TOOL_NOT_ALLOWED" if allowed == [] else None),
    ]
    assert [m["tool_call_id"] for m in state.messages if m["role"] == "tool"] == ["write-1", "next"]


@pytest.mark.parametrize(
    ("graph_tools", "step_tools", "approval"),
    [
        pytest.param(None, ["write"], False, id="step-only-pause"),
        pytest.param(["write"], None, False, id="graph-only-pause"),
        pytest.param(["write"], None, True, id="graph-only-approval"),
    ],
)
async def test_node_tool_resume_before_first_call(store, graph_tools, step_tools, approval):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(requires_approval=approval)
    async def write() -> str:
        calls.append("write")
        return "ok"

    @registry.register_tool()
    async def finish() -> str:
        calls.append("finish")
        return "done"

    ctx = RuntimeContext(user_id="u", roles=("user",))
    engine = make_engine(
        store, registry, follow_up=True, graph_tools=graph_tools, allowed_tools=step_tools
    )
    cancel = asyncio.Event()
    async for event in engine.astream(AgentState(), ctx, "go", cancel_event=cancel):
        if not approval and event.type == EventType.TOOL_CALL:
            cancel.set()
    assert calls == []
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest and latest.status == ("awaiting_approval" if approval else "paused")

    resumed = make_engine(store, registry, graph_tools=graph_tools, allowed_tools=step_tools)
    if approval:
        events = await collect(resumed.aresume(latest.state, ctx, approved=True))
    else:
        events = await collect(resumed.aresume_paused(latest.state, ctx))
    assert calls == ["write"]
    assert [
        (e.data["tool_call_id"], e.data["error_code"])
        for e in events if e.type == EventType.TOOL_RESULT
    ] == [("write-1", None), ("next", "TOOL_NOT_ALLOWED")]
    assert events[-1].data["status"] == "completed"


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("scenario", ["batch", "graph", "legacy", "rbac", "missing_node"])
async def test_node_tool_reload(store, approval, scenario):
    registry = ToolRegistry()
    cancel = asyncio.Event()
    calls = []

    @registry.register_tool(requires_approval=approval)
    async def write() -> str:
        calls.append("write")
        if not approval:
            cancel.set()
        return "ok"

    @registry.register_tool(roles=["user"], requires_approval=scenario != "rbac")
    async def finish() -> str:
        calls.append("finish")
        return "done"

    ctx = RuntimeContext(user_id="u", roles=("user",))
    allowed = ["write"] if scenario == "batch" else ["write", "finish"]
    engine = make_engine(store, registry, follow_up=True, allowed_tools=allowed)
    await collect(engine.astream(AgentState(), ctx, "go", cancel_event=cancel))
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest
    state = latest.state
    if scenario == "legacy":
        key = "pending_approval" if approval else "paused_state"
        state = AgentState.model_validate(state.model_dump(exclude={key: {"allowed_tools"}}))
    snapshot = state.pending_approval if approval else state.paused_state
    assert snapshot
    if scenario == "missing_node":
        snapshot.node = state.current_node = "removed"
    if scenario == "graph":
        snapshot.allowed_tools = None
    if scenario == "rbac":
        ctx = ctx.model_copy(update={"roles": ("guest",)})
    resumed = make_engine(store, registry, graph_tools=[] if scenario == "graph" else None)
    if approval:
        events = await collect(resumed.aresume(state, ctx, approved=True))
    else:
        events = await collect(resumed.aresume_paused(state, ctx))
    blocked = approval and scenario in {"graph", "legacy", "missing_node"}
    assert calls == ([] if blocked else ["write"])
    assert not state.pending_approval
    results = [e.data for e in events if e.type == EventType.TOOL_RESULT]
    assert results[-1]["error_code"] == (
        "PERMISSION_DENIED" if scenario == "rbac" else "TOOL_NOT_ALLOWED"
    )
    if blocked:
        assert results[0]["error_code"] == "TOOL_NOT_ALLOWED"
    assert [m["tool_call_id"] for m in state.messages if m["role"] == "tool"] == ["write-1", "next"]
    if scenario == "missing_node":
        assert events[-1].data["status"] == "error"
        assert not any(e.type == EventType.NODE_START for e in events)
    else:
        assert events[-1].data["status"] == "completed"


async def test_completion_wins_over_simultaneous_cancel(store: BaseCheckpointStore) -> None:
    registry = ToolRegistry()
    cancel = asyncio.Event()
    calls = []

    @registry.register_tool(roles=["user"])
    async def write() -> str:
        calls.append("write")
        cancel.set()
        return "receipt-1"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    events = await collect(engine.astream(AgentState(), ctx, "go", cancel_event=cancel))
    assert events[-1].data["status"] == "paused"
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest and latest.state.paused_state
    assert latest.state.messages[-1]["content"] == "receipt-1"
    assert not latest.state.paused_state.remaining_tool_calls
    resumed = await collect(engine.aresume_paused(latest.state, ctx))
    assert calls == ["write"]
    assert resumed[-1].data["status"] == "completed"
    assert not any(e.type == EventType.TOOL_CALL for e in resumed)
    assert [e.data["result"] for e in events if e.type == EventType.TOOL_RESULT] == ["receipt-1"]


async def test_replaying_approval_cannot_execute_or_overwrite_latest(store: BaseCheckpointStore):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt-1"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    assert state.pending_approval
    old = state.model_copy(deep=True)
    first = await collect(engine.aresume(state, ctx, approved=True))
    assert first[-1].data["status"] == "completed"
    replay = await collect(engine.aresume(old, ctx, approved=True))
    assert calls == ["write"]
    assert replay[-1].data["status"] == "error"
    assert not any(e.type == EventType.APPROVAL_RESOLVED for e in replay)
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest and latest.checkpoint_id == first[-1].data["checkpoint_id"]


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("disconnect", [False, True])
async def test_interrupted_write_requires_manual_verification(
    store, approval: bool, disconnect: bool
):
    registry = ToolRegistry()
    started = asyncio.Event()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=approval)
    async def write() -> str:
        calls.append("write")
        started.set()
        if len(calls) == 1:
            await asyncio.Event().wait()
        return "receipt"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    cancel = asyncio.Event()
    stream = engine.astream(state, ctx, "go", cancel_event=cancel)
    if approval:
        await collect(stream)
        assert state.pending_approval
        approval_id = state.pending_approval.approval_id
        stream = engine.aresume(state, ctx, approved=True, cancel_event=cancel)
    task = asyncio.create_task(collect(stream))
    await asyncio.wait_for(started.wait(), timeout=3)
    if disconnect:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        cancel.set()
        events = await asyncio.wait_for(task, timeout=3)
        assert events[-1].data["status"] == "paused"
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest and latest.state.paused_state
    assert latest.state.paused_state.reason == "tool_outcome_unknown"
    assert latest.state.paused_state.remaining_tool_calls == []
    assert latest.state.messages[-1]["tool_call_id"] == "write-1"
    if approval:
        record = await store.get_approval(approval_id)
        assert record and record.status == "approved"
    resumed = await collect(engine.aresume_paused(latest.state, ctx))
    assert resumed[-1].data["status"] == "paused"
    assert resumed[-1].data["checkpoint_id"] == latest.checkpoint_id
    old = latest.state.model_copy(deep=True)
    verified = await collect(engine.aresume_paused(latest.state, ctx, user_input="已核实，请总结"))
    assert verified[-1].data["status"] == "completed"
    await collect(engine.aresume_paused(old, ctx))
    assert (await store.get_latest_checkpoint(ctx.session_id)).status == "completed"
    assert calls == ["write"]


async def test_only_one_concurrent_decision_can_resolve_approval(store: BaseCheckpointStore):
    registry = ToolRegistry()

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        return "ok"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    assert state.pending_approval
    approval_id = state.pending_approval.approval_id
    results = await asyncio.gather(
        store.resolve_approval(approval_id, status="approved", reviewer_id="a"),
        store.resolve_approval(approval_id, status="rejected", reviewer_id="b"),
    )
    winners = [record for record in results if record is not None]
    assert len(winners) == 1
    assert await store.get_approval(approval_id) == winners[0]
    replay = await collect(engine.aresume(state, ctx, approved=True))
    assert replay[-1].data["status"] == "error"
    assert not any(e.type == EventType.TOOL_RESULT for e in replay)


async def test_rejected_snapshot_cannot_be_approved_without_checkpoint_backend():
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    engine = make_engine(None, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    old = state.model_copy(deep=True)
    rejected = await collect(engine.aresume(state, ctx, approved=False))
    assert rejected[-1].data["status"] == "completed"
    replay = await collect(engine.aresume(old, ctx, approved=True))
    assert calls == []
    assert replay[-1].data["status"] == "error"


async def test_cancel_after_approval_before_tool_start_does_not_requeue_write():
    store = MemoryCheckpointStore()
    registry = ToolRegistry()
    cancel = asyncio.Event()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    async for event in engine.aresume(state, ctx, approved=True, cancel_event=cancel):
        if event.type == EventType.APPROVAL_RESOLVED:
            cancel.set()
    assert state.pending_approval is None
    assert state.paused_state and not state.paused_state.remaining_tool_calls
    assert "未执行" in state.messages[-1]["content"]
    resumed = await collect(engine.aresume_paused(state, ctx))
    assert resumed[-1].data["status"] == "completed"
    assert calls == []


@pytest.mark.parametrize("approved", [True, False])
async def test_disconnect_at_decision_leaves_recoverable_checkpoint(store, approved):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    old = state.model_copy(deep=True)
    stream = engine.aresume(state, ctx, approved=approved)
    async for event in stream:
        if event.type == EventType.APPROVAL_RESOLVED:
            break
    await stream.aclose()
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest.status == "paused"
    assert latest.state.pending_approval is None
    assert latest.state.messages[-1]["tool_call_id"] == "write-1"
    replay = await collect(engine.aresume(old, ctx, approved=True))
    assert replay[-1].data["status"] == "error"
    continued = await collect(engine.aresume_paused(latest.state, ctx, user_input="已核实，请总结"))
    assert continued[-1].data["status"] == "completed"
    assert not calls


async def test_stale_pause_cannot_repeat_a_write(store):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"])
    async def write() -> str:
        calls.append("write")
        return "receipt"

    ctx = RuntimeContext(user_id="u", roles=("user",))
    engine = make_engine(store, registry)
    cancel = asyncio.Event()
    async for event in engine.astream(AgentState(), ctx, "go", cancel_event=cancel):
        if event.type == EventType.TOOL_CALL:
            cancel.set()
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert not calls and latest.state.paused_state.remaining_tool_calls
    snapshots = [latest.state.model_copy(deep=True) for _ in range(3)]
    results = await asyncio.gather(*(collect(engine.aresume_paused(s, ctx)) for s in snapshots[:2]))
    assert calls == ["write"]
    assert sorted(r[-1].data["status"] for r in results) == ["completed", "error"]
    completed = await store.get_latest_checkpoint(ctx.session_id)
    replay = await collect(engine.aresume_paused(snapshots[2], ctx))
    assert replay[-1].data["status"] == "error"
    assert calls == ["write"]
    assert (
        await store.get_latest_checkpoint(ctx.session_id)
    ).checkpoint_id == completed.checkpoint_id


async def test_approval_result_storage_outage_requires_verification(store, monkeypatch):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    async def offline(*args, **kwargs):
        raise OSError("offline")

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    with monkeypatch.context() as m:
        m.setattr(store, "save_checkpoint", offline)
        with pytest.raises(OSError, match="offline"):
            await collect(engine.aresume(state, ctx, approved=True))
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest.state.pending_approval is None
    assert latest.state.paused_state.reason == "tool_outcome_unknown"
    events = await collect(engine.aresume_paused(latest.state, ctx))
    assert events[-1].data["status"] == "paused"
    assert calls == ["write"]


async def test_old_pending_approval_cannot_replace_newer_checkpoint(store):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "ok"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    newer = await store.save_checkpoint(
        ctx.session_id, AgentState(), ctx, graph_name="test", status="completed"
    )
    result = await collect(engine.aresume(state, ctx, approved=True))
    assert not calls
    assert result[-1].data["status"] == "error"
    assert (await store.get_latest_checkpoint(ctx.session_id)).checkpoint_id == newer.checkpoint_id


async def test_concurrent_approval_is_durable_after_losing_transaction(store):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    aid = state.pending_approval.approval_id
    results = await asyncio.gather(
        *(
            collect(engine.aresume(state.model_copy(deep=True), ctx, approved=True))
            for _ in range(2)
        )
    )
    assert sorted(r[-1].data["status"] for r in results) == ["completed", "error"]
    assert (await store.get_approval(aid)).status == "approved"
    assert (await collect(engine.aresume(state, ctx, approved=True)))[-1].data["status"] == "error"
    assert calls == ["write"]


async def test_missing_approval_record_does_not_strand_session(store, monkeypatch):
    registry = ToolRegistry()

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        pytest.fail("未获审批不得调用")

    async def fail(*args):
        raise OSError("approval unavailable")

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    with monkeypatch.context() as m:
        m.setattr(store, "save_approval", fail)
        await collect(engine.astream(AgentState(), ctx, "go"))
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest.status == "paused" and latest.state.pending_approval is None
    result = await collect(engine.aresume_paused(latest.state, ctx, user_input="停止操作"))
    assert result[-1].data["status"] == "completed"


async def test_transient_result_save_failure_preserves_tool_batch(store, monkeypatch):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    @registry.register_tool(roles=["user"])
    async def finish() -> str:
        calls.append("finish")
        return "done"

    engine = make_engine(store, registry, follow_up=True)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    state = AgentState()
    await collect(engine.astream(state, ctx, "go"))
    save = store.save_checkpoint

    async def fail_once(*args, **kwargs):
        monkeypatch.setattr(store, "save_checkpoint", save)
        raise OSError("result unavailable")

    monkeypatch.setattr(store, "save_checkpoint", fail_once)
    await collect(engine.aresume(state, ctx, approved=True))
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest.state.messages[-1]["content"] == "receipt"
    assert latest.state.paused_state.remaining_tool_calls[0]["name"] == "finish"
    await collect(engine.aresume_paused(latest.state, ctx))
    assert calls == ["write", "finish"]


@pytest.mark.parametrize("interruption", [asyncio.CancelledError, OSError])
async def test_interruption_after_saving_pending_approval_keeps_it_resolvable(
    store, monkeypatch, interruption
):
    registry = ToolRegistry()
    calls = []

    @registry.register_tool(roles=["user"], requires_approval=True)
    async def write() -> str:
        calls.append("write")
        return "receipt"

    engine = make_engine(store, registry)
    ctx = RuntimeContext(user_id="u", roles=("user",))
    save = store.save_approval

    async def interrupt(*args):
        await save(*args)
        raise interruption()

    monkeypatch.setattr(store, "save_approval", interrupt)
    stream = engine.astream(AgentState(), ctx, "go")
    if interruption is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await collect(stream)
    else:
        await collect(stream)
    pending = await store.get_pending_approval(ctx.session_id)
    latest = await store.get_latest_checkpoint(ctx.session_id)
    assert latest.checkpoint_id == pending.checkpoint_id
    result = await collect(engine.aresume(latest.state, ctx, approved=True))
    assert result[-1].data["status"] == "completed"
    assert calls == ["write"]
