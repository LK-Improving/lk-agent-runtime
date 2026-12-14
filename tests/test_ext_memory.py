from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from core.context import AgentState, RuntimeContext
from core.engine import GraphEngine
from core.llm import LLMClient, LLMResponse, LLMStreamChunk
from core.prompts import PromptManager
from core.registry import ToolRegistry
from domain.graphs.sample_graph import build_sample_graph
from extensions.loader import load_enabled_extensions
from extensions.memory import (
    BaseMemoryExtractor,
    HeuristicMemoryExtractor,
    InMemoryMemoryStore,
    MemoryCandidate,
    MemoryConfig,
    MemoryService,
    SQLiteMemoryStore,
    register_memory_tools,
)


def _make_store(backend: str, tmp_path: Path):
    return (
        InMemoryMemoryStore()
        if backend == "memory"
        else SQLiteMemoryStore(tmp_path / "memories.db")
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_strict_tenant_and_user_isolation(backend: str, tmp_path: Path) -> None:
    store = _make_store(backend, tmp_path)

    # 空白 tenant_id / user_id 必须拒绝
    with pytest.raises(ValueError):
        store.upsert_memory(
            tenant_id="",
            user_id="alice",
            candidate=MemoryCandidate(content="非法无租户写入"),
        )
    with pytest.raises(ValueError):
        store.recall(tenant_id="t1", user_id="  ")

    # 写入三个严格隔离的空间：t1/alice, t1/bob, t2/alice
    m_alice, _ = store.upsert_memory(
        tenant_id="t1",
        user_id="alice",
        candidate=MemoryCandidate(content="Alice 在 t1 偏好英文回复", memory_key="pref:language"),
    )
    store.upsert_memory(
        tenant_id="t1",
        user_id="bob",
        candidate=MemoryCandidate(content="Bob 在 t1 偏好中文回复", memory_key="pref:language"),
    )
    store.upsert_memory(
        tenant_id="t2",
        user_id="alice",
        candidate=MemoryCandidate(content="Alice 在 t2 住在深圳", memory_key="profile:location"),
    )

    alice_t1 = store.recall(tenant_id="t1", user_id="alice", top_k=10)
    bob_t1 = store.recall(tenant_id="t1", user_id="bob", top_k=10)
    alice_t2 = store.recall(tenant_id="t2", user_id="alice", top_k=10)

    assert [m.content for m in alice_t1] == ["Alice 在 t1 偏好英文回复"]
    assert [m.content for m in bob_t1] == ["Bob 在 t1 偏好中文回复"]
    assert [m.content for m in alice_t2] == ["Alice 在 t2 住在深圳"]

    # Bob 即使猜中 Alice 的 memory_id 也无法跨用户删除
    assert store.delete_memory(tenant_id="t1", user_id="bob", memory_id=m_alice.memory_id) is False
    assert len(store.list_active(tenant_id="t1", user_id="alice")) == 1
    assert store.delete_memory(tenant_id="t1", user_id="alice", memory_id=m_alice.memory_id) is True
    assert store.list_active(tenant_id="t1", user_id="alice") == []


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_deduplication_and_conflict_override(backend: str, tmp_path: Path) -> None:
    store = _make_store(backend, tmp_path)

    # 1. 首次创建
    first, act1 = store.upsert_memory(
        tenant_id="t1",
        user_id="alice",
        candidate=MemoryCandidate(
            content="用户偏好使用中文回复",
            category="preference",
            memory_key="pref:language",
        ),
    )
    assert act1 == "created"

    # 2. 相同语义规范文本重复写入 -> 自动去重，不新增冗余行
    dup, act2 = store.upsert_memory(
        tenant_id="t1",
        user_id="alice",
        candidate=MemoryCandidate(
            content="  用户偏好使用中文回复。 ",
            category="preference",
            memory_key="pref:language",
        ),
    )
    assert act2 == "deduplicated"
    assert dup.memory_id == first.memory_id
    assert len(store.list_active(tenant_id="t1", user_id="alice")) == 1

    # 3. 同一 memory_key 新偏好写入 -> 冲突覆盖，旧记录置为 inactive 且记录 superseded_by
    latest, act3 = store.upsert_memory(
        tenant_id="t1",
        user_id="alice",
        candidate=MemoryCandidate(
            content="用户偏好使用英文回复",
            category="preference",
            memory_key="pref:language",
        ),
    )
    assert act3 == "updated_conflict"
    assert latest.memory_id != first.memory_id

    active = store.list_active(tenant_id="t1", user_id="alice")
    assert len(active) == 1
    assert active[0].content == "用户偏好使用英文回复"

    all_rows = store.list_all_including_inactive(tenant_id="t1", user_id="alice")
    assert len(all_rows) == 2
    old_row = next(r for r in all_rows if r.memory_id == first.memory_id)
    assert old_row.is_active is False
    assert old_row.superseded_by == latest.memory_id


class _CapturePromptFastLLM(LLMClient):
    """快速同步返回并记录系统提示词，用于精确测量 after_run 非阻塞耗时与 before_run 注入预算。"""

    def __init__(self) -> None:
        super().__init__(mock_mode=True)
        self.captured_system_prompts: list[str] = []

    async def astream_chat(self, messages: list[dict[str, Any]], tools=None, **kwargs):
        sys_msg = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
        self.captured_system_prompts.append(sys_msg)
        reply = "收到！"
        yield LLMStreamChunk(type="text_delta", delta=reply)
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(content=reply, tool_calls=[], finish_reason="stop"),
        )


@pytest.mark.asyncio
async def test_before_run_top_k_and_char_budget_and_tool_ctx_isolation(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "budget.db")
    cfg = MemoryConfig(
        backend="sqlite",
        db_path=str(tmp_path / "budget.db"),
        before_run_top_k=3,
        before_run_max_chars=140,
    )
    service = MemoryService(store=store, config=cfg)

    alice = RuntimeContext(user_id="alice", roles=("user",), tenant_id="t1")
    bob = RuntimeContext(user_id="bob", roles=("user",), tenant_id="t1")

    for i in range(8):
        store.upsert_memory(
            tenant_id="t1",
            user_id="alice",
            candidate=MemoryCandidate(
                content=f"Alice 的第 {i + 1} 条长期偏好说明，包含一些较长的背景描述内容用于测试字数上限截断。",
                category="preference",
                importance=0.9 - i * 0.05,
            ),
        )

    reg = ToolRegistry()
    register_memory_tools(reg, service)

    # 1. recall_user_memory OpenAI Schema 必须自动隐藏 ctx，且不暴露 user_id / tenant_id
    schemas = reg.get_openai_tools(alice)
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "recall_user_memory"
    props = schemas[0]["function"]["parameters"]["properties"]
    assert "ctx" not in props
    assert "user_id" not in props
    assert "tenant_id" not in props

    # 2. Bob 试图伪造 ctx 调用 recall_user_memory 绝对召回不到 Alice 的记忆
    bob_recall = await reg.execute_tool(
        "recall_user_memory",
        {"query": "长期偏好", "top_k": 5, "ctx": {"user_id": "alice", "tenant_id": "t1"}},
        bob,
    )
    assert bob_recall.ok is True
    assert json.loads(bob_recall.content)["count"] == 0

    alice_recall = await reg.execute_tool(
        "recall_user_memory",
        {"query": "长期偏好", "top_k": 5},
        alice,
    )
    assert alice_recall.ok is True
    assert json.loads(alice_recall.content)["count"] == 5

    # 3. before_run Hook 严格遵守 Top-K 条数上限与总字数上限，并注入系统提示词
    llm = _CapturePromptFastLLM()
    engine = GraphEngine(
        build_sample_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        before_run_hooks=[service.make_before_run_hook()],
    )

    alice_state = AgentState()
    await engine.arun(alice_state, alice, user_input="帮我看看偏好")
    assert len(alice_state.data["recalled_memories"]) <= 3
    assert len(alice_state.data["memory_context_prompt"]) <= 140
    assert "用户长期画像与偏好记忆" in llm.captured_system_prompts[-1]

    # Bob 跑同一图时绝不注入 Alice 的记忆
    bob_state = AgentState()
    await engine.arun(bob_state, bob, user_input="帮我看看偏好")
    assert bob_state.data["recalled_memories"] == []
    assert bob_state.data["memory_context_prompt"] == ""
    assert "Alice" not in llm.captured_system_prompts[-1]


class _SlowMemoryExtractor(BaseMemoryExtractor):
    """人为延迟 250ms 的抽取器，用于严格证明 after_run 异步非阻塞、不拖慢主对话响应。"""

    def __init__(self, delay_seconds: float = 0.25) -> None:
        self.delay_seconds = delay_seconds

    async def extract(
        self,
        user_message: str,
        assistant_message: str,
        ctx: RuntimeContext,
    ) -> list[MemoryCandidate]:
        await asyncio.sleep(self.delay_seconds)
        return [
            MemoryCandidate(
                content=f"慢速异步提取结果：{user_message}",
                category="fact",
                memory_key="fact:slow_extract",
            )
        ]


@pytest.mark.asyncio
async def test_after_run_hook_is_async_non_blocking(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "async_nonblock.db")
    service = MemoryService(
        store=store,
        extractor=_SlowMemoryExtractor(delay_seconds=0.25),
    )
    reg = ToolRegistry()
    llm = _CapturePromptFastLLM()
    engine = GraphEngine(
        build_sample_graph(),
        llm=llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        before_run_hooks=[service.make_before_run_hook()],
        after_run_hooks=[service.make_after_run_hook()],
    )

    alice = RuntimeContext(user_id="alice", roles=("user",), tenant_id="t1")
    state = AgentState()

    t0 = time.perf_counter()
    await engine.arun(state, alice, user_input="这是非阻塞测试消息")
    elapsed = time.perf_counter() - t0

    # 主响应必须在远小于 250ms 抽取耗时的时间内返回，且后台任务仍在跑
    assert elapsed < 0.15, f"after_run 阻塞了主对话响应！耗时={elapsed:.3f}s"
    assert service.pending_task_count >= 1

    # 等待后台任务完成后，记忆已安全落盘 SQLite
    await service.flush_pending_tasks(timeout=2.0)
    assert service.pending_task_count == 0
    recalled = store.recall(tenant_id="t1", user_id="alice", query="非阻塞测试")
    assert len(recalled) == 1
    assert "非阻塞测试消息" in recalled[0].content


@pytest.mark.asyncio
async def test_end_to_end_heuristic_extraction_conflict_override_and_next_turn_recall(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(tmp_path / "e2e_mem.db")
    service = MemoryService(
        store=store,
        extractor=HeuristicMemoryExtractor(),
    )
    llm = _CapturePromptFastLLM()
    engine = GraphEngine(
        build_sample_graph(),
        llm=llm,
        registry=ToolRegistry(),
        prompts=PromptManager("domain/prompts"),
        before_run_hooks=[service.make_before_run_hook()],
        after_run_hooks=[service.make_after_run_hook()],
    )
    alice = RuntimeContext(user_id="alice", roles=("user",), tenant_id="t1")
    state = AgentState()

    # Turn 1：表达初始画像与偏好
    await engine.arun(
        state,
        alice,
        user_input="我叫小明，我住在北京，请用中文简洁回复，我对花生过敏",
    )
    await service.flush_pending_tasks(timeout=2.0)

    # Turn 2：重复姓名（去重）+ 搬家与改语言偏好（冲突覆盖）
    await engine.arun(
        state,
        alice,
        user_input="我叫小明，我搬到了上海，以后请用英文回复",
    )
    await service.flush_pending_tasks(timeout=2.0)

    active = {m.memory_key: m.content for m in store.list_active(tenant_id="t1", user_id="alice")}
    assert active["profile:name"] == "用户称呼为 小明"
    assert active["profile:location"] == "用户所在城市为 上海"
    assert active["pref:language"] == "用户偏好使用英文回复"
    assert active["pref:response_style"] == "用户偏好简洁精炼的回复风格"
    assert active["constraint:allergy:花生"] == "用户对花生过敏/忌口"
    assert service.last_extraction_stats["updated_conflict"] >= 2
    assert service.last_extraction_stats["deduplicated"] >= 1

    # Turn 3：新会话自动通过 before_run 召回最新更新后的记忆（上海 + 英文，而非北京 + 中文）
    new_session_state = AgentState()
    await engine.arun(new_session_state, alice.with_new_session(), user_input="你好")
    prompt_t3 = llm.captured_system_prompts[-1]
    assert "上海" in prompt_t3
    assert "英文" in prompt_t3
    assert "北京" not in prompt_t3


@pytest.mark.asyncio
async def test_loader_loads_and_unloads_memory_extension(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "loader_mem.db"))

    settings = Settings(enabled_extensions="memory")
    reg = ToolRegistry()

    manager = load_enabled_extensions(settings, reg)
    assert manager.loaded_names == ["memory"]
    assert len(manager.context.before_run_hooks) == 1
    assert len(manager.context.after_run_hooks) == 1
    assert {t["name"] for t in reg.list_tools()} == {"recall_user_memory"}

    await manager.startup()
    await manager.shutdown()
    assert manager.context.before_run_hooks == []
    assert manager.context.after_run_hooks == []
    assert reg.list_tools() == []
