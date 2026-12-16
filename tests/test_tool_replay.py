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


@pytest.fixture(params=["memory", "sqlite"])
async def store(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[BaseCheckpointStore]:
    backend = (
        MemoryCheckpointStore()
        if request.param == "memory"
        else SQLAlchemyCheckpointStore(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    )
    await backend.initialize(auto_create_tables=True)
    try:
        yield backend
    finally:
        await backend.close()


def make_engine(store: BaseCheckpointStore | None, registry: ToolRegistry) -> GraphEngine:
    async def mock(messages, tools):
        calls = (
            []
            if any(m["role"] == "tool" for m in messages)
            else [ToolCallRequest(id="write-1", name="write", arguments_raw="{}", arguments={})]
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
        async for event in runtime.run_llm_step(state, ctx, system_prompt="test", node_name="step"):
            yield event

    graph = StateGraph().add_node("step", step).set_entry_point("step")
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
async def test_interrupted_write_requires_manual_verification(approval: bool, disconnect: bool):
    store = MemoryCheckpointStore()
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
    verified = await collect(engine.aresume_paused(latest.state, ctx, user_input="已核实，请总结"))
    assert verified[-1].data["status"] == "completed"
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
