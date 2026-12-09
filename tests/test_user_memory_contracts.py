"""用户长期记忆契约、记忆边界与事件载荷单元测试（不依赖数据库）。"""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from shutil import copy2
from typing import Any, cast

import pytest
from agent_runtime.bootstrap.api import create_app
from agent_runtime.bootstrap.providers import ModelRuntime
from agent_runtime.bootstrap.server import load_server_settings
from agent_runtime.bootstrap.shared import SharedRuntimeAssembly
from agent_runtime.context.boundary import require_memory_boundary
from agent_runtime.context.pipeline import ContextPipeline
from agent_runtime.contracts.context import (
    ContextProfile,
    ContextSnapshot,
    ContextTurn,
    MemoryBoundaryProfile,
    ModelCallPurpose,
    source_hash,
)
from agent_runtime.contracts.events import RuntimeEvent, UserMemoryProposedPayload
from agent_runtime.contracts.execution import ExecutionProfile
from agent_runtime.contracts.hashing import RunRequest, canonical_hash, canonical_json
from agent_runtime.contracts.models import ModelResult, ModelUsage, ResolvedModelRoute
from agent_runtime.contracts.release import BudgetProfile, ReleaseManifest
from agent_runtime.contracts.runtime import ClaimedRun, Principal, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, CostSpec, Effect, ToolSpec
from agent_runtime.contracts.user_memory import (
    CreateUserMemoryRequest,
    UpdateUserMemoryRequest,
    UserMemoryItem,
    UserMemoryProfile,
    UserMemoryProposal,
    UserMemorySnapshot,
    UserMemorySnapshotEntry,
    memory_content_hash,
    snapshot_content_hash,
)
from agent_runtime.graphs.agent import AgentEngine, GovernanceBlocked
from agent_runtime.tools.reads import ReadCoordinator, RegisteredRead, validate_read_entries
from agent_runtime.tools.user_memory import (
    USER_MEMORY_PROPOSE_TOOL_NAME,
    RegisteredMemoryProposal,
    UserMemoryCoordinator,
    UserMemoryProposeInput,
    UserMemoryProposeOutput,
    registered_user_memory_propose,
    user_memory_propose_binding,
    validate_user_memory_entries,
)
from agent_runtime.tools.writes import RegisteredWrite, WriteRegistry
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError


def _manifest(*, memory_profile_ref: str, context_boundary: object | None) -> ReleaseManifest:
    spec = AgentSpec(
        agent_id="assistant",
        release_id="assistant-dev@1",
        graph_template="bounded_tool_agent",
        graph_version="create-agent-governed@1",
        prompt_ref="assistant/system@1",
        model_profile_ref="qwen-tool-model@1",
        policy_profile_ref="core-read-only@1",
        budget_profile_ref="bounded-estimate-standard@1",
        memory_profile_ref=memory_profile_ref,
        evaluation_profile_ref="core-regression@1",
        completion_validator_ref="core.default-completion@1",
        timeout_profile_ref="standard-interactive@1",
        stream_profile_ref="answer-no-retry-after-publish@1",
    )
    profiles = {} if context_boundary is None else {"context_boundary": context_boundary}
    return ReleaseManifest(
        spec=spec,
        source_revision="test-rev",
        source_tree_hash="a" * 64,
        dependency_lock_hash="b" * 64,
        prompt_hash="c" * 64,
        tool_schema_hashes={},
        model_profile=JsonSnapshot.capture({"model": "test"}),
        profiles=JsonSnapshot.capture(profiles),
        environment_profile_hash="d" * 64,
    )


def test_user_memory_profile_defaults_and_fixed_flags() -> None:
    profile = UserMemoryProfile()
    assert profile.version == "user-memory@1"
    assert profile.memory_profile_ref == "user-memory@1"
    assert profile.max_constraints == 32
    assert profile.max_preferences == 32
    assert profile.max_total_chars == 2500
    assert profile.proposal_ttl_seconds == 900
    assert profile.automatic_long_term_profile is False
    assert profile.semantic_history_recall is False
    assert profile.complex_fact_extraction is False

    for flag in (
        "automatic_long_term_profile",
        "semantic_history_recall",
        "complex_fact_extraction",
    ):
        with pytest.raises(ValidationError):
            UserMemoryProfile.model_validate({flag: True})


def test_require_memory_boundary_supports_both_profiles_and_rejects_mismatch() -> None:
    session_manifest = _manifest(
        memory_profile_ref="session-only@1",
        context_boundary=MemoryBoundaryProfile().model_dump(mode="json"),
    )
    assert isinstance(require_memory_boundary(session_manifest), MemoryBoundaryProfile)

    user_mem_manifest = _manifest(
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )
    assert isinstance(require_memory_boundary(user_mem_manifest), UserMemoryProfile)

    mismatched = _manifest(
        memory_profile_ref="user-memory@1",
        context_boundary=MemoryBoundaryProfile().model_dump(mode="json"),
    )
    with pytest.raises(RuntimeFault) as exc_info:
        require_memory_boundary(mismatched)
    assert exc_info.value.code == "MEMORY_PROFILE_NOT_INSTALLED"

    unknown_boundary = _manifest(
        memory_profile_ref="user-memory@1",
        context_boundary={"version": "unknown-memory@1"},
    )
    with pytest.raises(RuntimeFault) as exc_info:
        require_memory_boundary(unknown_boundary)
    assert exc_info.value.code == "MEMORY_CAPABILITY_NOT_INSTALLED"


def test_request_and_model_invariants() -> None:
    with pytest.raises(ValidationError):
        CreateUserMemoryRequest(kind="constraint", text="   ", idempotency_key="idem-1")
    with pytest.raises(ValidationError):
        UpdateUserMemoryRequest(expected_revision=1, text="\t\n ")

    now = datetime.now(UTC)
    digest = memory_content_hash(
        tenant_id="t1",
        subject_id="u1",
        application_id="app1",
        kind="constraint",
        item_key="diet.peanut",
        text="不要推荐含花生的食物",
        source_kind="user_api",
    )
    active = UserMemoryItem(
        memory_id="mem_1",
        kind="constraint",
        item_key="diet.peanut",
        text="不要推荐含花生的食物",
        content_hash=digest,
        source_kind="user_api",
        revision=1,
        state="active",
        created_at=now,
        updated_at=now,
    )
    assert active.text == "不要推荐含花生的食物"

    with pytest.raises(ValidationError):
        UserMemoryItem(
            memory_id="mem_1",
            kind="constraint",
            text="不应残留正文",
            content_hash=digest,
            source_kind="user_api",
            revision=2,
            state="deleted",
            created_at=now,
            updated_at=now,
            deleted_at=now,
            purged_at=now,
        )

    with pytest.raises(ValidationError):
        UserMemoryProposal(
            proposal_id="mprop_1",
            run_id="run_1",
            session_id="sess_1",
            operation_id="mem_op_1",
            logical_call_id="call_1",
            kind="preference",
            text="被拒绝时不能保留正文",
            state="rejected",
            expires_at=now,
            created_at=now,
            decided_at=now,
            purged_at=now,
        )


def test_snapshot_and_proposed_event_contracts() -> None:
    now = datetime.now(UTC)
    entries = (UserMemorySnapshotEntry(memory_id="mem_1", text="少盐"),)
    digest = snapshot_content_hash(entries, ())
    snap = UserMemorySnapshot(
        run_id="run_1",
        constraints=entries,
        preferences=(),
        content_hash=digest,
        captured_at=now,
    )
    assert not snap.is_empty
    payload = snap.to_context_payload()
    assert payload["kind"] == "user_memory"
    assert payload["content_hash"] == digest

    empty = UserMemorySnapshot(
        run_id="run_2",
        constraints=(),
        preferences=(),
        content_hash=canonical_hash({"constraints": [], "preferences": []}),
        captured_at=now,
    )
    assert empty.is_empty

    event = RuntimeEvent(
        run_id="run_1",
        seq=1,
        type="user_memory.proposed",
        timestamp=now,
        payload={
            "proposal_id": "mprop_1",
            "kind": "constraint",
            "item_key": "diet.peanut",
            "expires_at": now.isoformat(),
        },
    )
    typed = event.typed_payload()
    assert isinstance(typed, UserMemoryProposedPayload)
    assert typed.proposal_id == "mprop_1"


def _stub_model_loader(
    root: Path,
    *,
    model_profile_ref: str,
    environment_profile_hash: str,
    now: datetime,
) -> ModelRuntime:
    profile = ExecutionProfile(
        route=ResolvedModelRoute(
            provider="stub",
            model=model_profile_ref,
            adapter_ref="stub.chat@1",
            configuration_hash=canonical_hash({"ref": model_profile_ref}),
            max_output_tokens=1000,
            context_window_tokens=32768,
            capabilities=frozenset({"tool_calling"}),
            capabilities_verified=True,
        ),
        budget=BudgetProfile(
            version="test-budget@1",
            max_input_tokens=4000,
            max_output_tokens=1000,
            max_total_tokens=8000,
            execution_budget_ms=120000,
        ),
    )
    return ModelRuntime(profile, cast(Any, object()), None, lambda: True)


def _prepare_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, memory_profile_ref: str, enabled: str | None
) -> Path:
    repo = Path(__file__).resolve().parents[1]
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "config/prompts/assistant/system.txt",
        "config/prompts/context/summary.txt",
        "config/prompts/runtime/protocol.txt",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        copy2(repo / rel, dst)

    agent_cfg = json.loads((repo / "config/agents/assistant.json").read_text("utf-8"))
    agent_cfg["memory_profile_ref"] = memory_profile_ref
    agent_dst = tmp_path / "config/agents/assistant.json"
    agent_dst.parent.mkdir(parents=True, exist_ok=True)
    agent_dst.write_text(json.dumps(agent_cfg), encoding="utf-8")

    identities = tmp_path / "identities.json"
    identities.write_text(
        json.dumps(
            {
                "dev-token-" + "x" * 32: {
                    "tenant_id": "t1",
                    "subject_id": "u1",
                    "application_id": "app1",
                    "roles": ["user"],
                    "resource_scopes": [],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_RUNTIME_DATABASE_DSN", "postgresql://user:pass@127.0.0.1:5432/test")
    monkeypatch.setenv("AGENT_RUNTIME_AUTH_MODE", "development")
    monkeypatch.setenv("AGENT_RUNTIME_DEV_IDENTITY_FILE", str(identities))
    monkeypatch.setenv("AGENT_RUNTIME_AGENT_PROFILES", "assistant")
    monkeypatch.setenv("AGENT_RUNTIME_PLUGIN_MODULES", "")
    monkeypatch.setenv("AGENT_RUNTIME_RAG_ENABLED", "false")
    if enabled is None:
        monkeypatch.delenv("AGENT_RUNTIME_USER_MEMORY_ENABLED", raising=False)
    else:
        monkeypatch.setenv("AGENT_RUNTIME_USER_MEMORY_ENABLED", enabled)
    return tmp_path


def test_user_memory_switch_and_shared_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 缺省关闭，session-only@1 正常装配且不创建仓储
    ws1 = _prepare_workspace(
        tmp_path / "case1", monkeypatch, memory_profile_ref="session-only@1", enabled=None
    )
    settings = load_server_settings(ws1)
    assert settings.user_memory_enabled is False
    shared1 = SharedRuntimeAssembly(ws1, model_loader=_stub_model_loader)
    assert shared1.user_memory is None
    assert shared1.record_for("assistant").user_memory_enabled is False
    assert (
        shared1.manifest_for("assistant").profiles.as_object()["context_boundary"]["version"]
        == "session-memory-boundary@1"
    )

    # 2. 开关关闭时引用 user-memory@1 必须失败（503）
    ws2 = _prepare_workspace(
        tmp_path / "case2", monkeypatch, memory_profile_ref="user-memory@1", enabled="false"
    )
    with pytest.raises(RuntimeFault) as exc_info:
        SharedRuntimeAssembly(ws2, model_loader=_stub_model_loader)
    assert exc_info.value.code == "USER_MEMORY_NOT_INSTALLED"
    assert exc_info.value.status == 503

    # 3. 开关打开（大小写不敏感）+ user-memory@1 正常装配且版本取证无漂移
    ws3 = _prepare_workspace(
        tmp_path / "case3", monkeypatch, memory_profile_ref="user-memory@1", enabled="TRUE"
    )
    shared3 = SharedRuntimeAssembly(ws3, model_loader=_stub_model_loader)
    assert shared3.user_memory is not None
    assert shared3.record_for("assistant").user_memory_enabled is True
    manifest3 = shared3.manifest_for("assistant")
    assert manifest3.profiles.as_object()["context_boundary"]["version"] == "user-memory@1"
    assert any(
        b.name == USER_MEMORY_PROPOSE_TOOL_NAME for b in manifest3.spec.allowed_tools
    )
    assert f"{USER_MEMORY_PROPOSE_TOOL_NAME}@1" in manifest3.tool_schema_hashes.as_object()
    assert shared3.observe_execution_version(manifest3).differences(manifest3) == ()

    # 4. 开关打开但发布为 session-only@1：仓储已安装，但该 Agent 仍为 session-only@1 且不挂载提议工具
    ws4 = _prepare_workspace(
        tmp_path / "case4", monkeypatch, memory_profile_ref="session-only@1", enabled="true"
    )
    shared4 = SharedRuntimeAssembly(ws4, model_loader=_stub_model_loader)
    assert shared4.user_memory is not None
    assert shared4.record_for("assistant").user_memory_enabled is False
    assert shared4.record_for("assistant").user_memory_entries == ()
    assert all(
        b.name != USER_MEMORY_PROPOSE_TOOL_NAME
        for b in shared4.manifest_for("assistant").spec.allowed_tools
    )
    assert (
        shared4.manifest_for("assistant").profiles.as_object()["context_boundary"]["version"]
        == "session-memory-boundary@1"
    )


def test_api_release_registration_rejects_uninstalled_user_memory() -> None:
    manifest = _manifest(
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )

    # 非 release_admin 角色必须先返回 403，不得通过 503 探测开关状态
    plain_actor = Principal(
        tenant_id="t1", subject_id="u1", application_id="app1", roles=frozenset({"user"})
    )
    app_plain = create_app(cast(Any, object()), lambda _: plain_actor, user_memory=None)
    resp_forbidden = TestClient(app_plain).post(
        "/api/v1/agents/assistant/releases",
        json=manifest.model_dump(mode="json"),
    )
    assert resp_forbidden.status_code == 403
    assert resp_forbidden.json() == {"code": "FORBIDDEN"}

    # release_admin 注册未安装的 user-memory@1 发布返回 503
    admin_actor = Principal(
        tenant_id="t1",
        subject_id="admin1",
        application_id="app1",
        roles=frozenset({"release_admin"}),
    )
    app_admin = create_app(cast(Any, object()), lambda _: admin_actor, user_memory=None)
    resp = TestClient(app_admin).post(
        "/api/v1/agents/assistant/releases",
        json=manifest.model_dump(mode="json"),
    )
    assert resp.status_code == 503
    assert resp.json() == {"code": "USER_MEMORY_NOT_INSTALLED"}


class _StubContextSource:
    def __init__(self, turns: tuple[ContextTurn, ...]) -> None:
        self.turns = turns

    async def load(
        self, run: ClaimedRun, owner: str, profile: ContextProfile
    ) -> ContextSnapshot:
        return ContextSnapshot(
            source_revision=len(self.turns),
            turns=self.turns,
            protected_state=JsonSnapshot.capture({}),
        )


class _StubArtifactProjector:
    async def project_messages(
        self,
        run: ClaimedRun,
        owner: str,
        messages: JsonSnapshot,
        *,
        source_run_id: str | None = None,
    ) -> JsonSnapshot:
        return messages


class _StubUserMemoryStore:
    def __init__(self, snapshot: UserMemorySnapshot) -> None:
        self.snapshot = snapshot
        self.capture_calls = 0

    async def capture_snapshot(self, run: ClaimedRun, owner: str) -> UserMemorySnapshot:
        self.capture_calls += 1
        return self.snapshot


def _claimed_run(
    *,
    context_profile: ContextProfile,
    memory_profile_ref: str,
    context_boundary: dict[str, Any],
    turns: tuple[ContextTurn, ...] = (),
    message: str = "今天吃什么？",
) -> ClaimedRun:
    spec = AgentSpec(
        agent_id="assistant",
        release_id="assistant-dev@1",
        graph_template="bounded_tool_agent",
        graph_version="create-agent-governed@1",
        prompt_ref="assistant/system@1",
        model_profile_ref="qwen-tool-model@1",
        policy_profile_ref="core-read-only@1",
        budget_profile_ref="bounded-estimate-standard@1",
        memory_profile_ref=memory_profile_ref,
        evaluation_profile_ref="core-regression@1",
        completion_validator_ref="core.default-completion@1",
        timeout_profile_ref="standard-interactive@1",
        stream_profile_ref="answer-no-retry-after-publish@1",
    )
    manifest = ReleaseManifest(
        spec=spec,
        source_revision="test-rev",
        source_tree_hash="a" * 64,
        dependency_lock_hash="b" * 64,
        prompt_hash="c" * 64,
        tool_schema_hashes={},
        model_profile=JsonSnapshot.capture({"model": "test"}),
        profiles=JsonSnapshot.capture(
            {
                "context": context_profile.model_dump(mode="json"),
                "context_boundary": context_boundary,
            }
        ),
        environment_profile_hash="d" * 64,
    )
    history = [m for t in turns for m in t.messages.as_object_array()]
    return ClaimedRun(
        run_id="run-current",
        session_id="sess-1",
        principal=Principal(tenant_id="t1", subject_id="u1", application_id="app1"),
        request=RunRequest(request_id="req-1", message=message, expected_revision=len(turns)),
        manifest=manifest,
        execution_deadline=datetime.now(UTC) + timedelta(minutes=2),
        history=JsonSnapshot.capture(history),
    )


def _exec_profile(*, max_input_tokens: int = 4000) -> ExecutionProfile:
    return ExecutionProfile(
        route=ResolvedModelRoute(
            provider="stub",
            model="qwen-tool-model@1",
            adapter_ref="stub.chat@1",
            configuration_hash="e" * 64,
            max_output_tokens=200,
            context_window_tokens=32768,
            capabilities=frozenset({"tool_calling"}),
            capabilities_verified=True,
        ),
        budget=BudgetProfile(
            version="test-budget@1",
            max_input_tokens=max_input_tokens,
            max_output_tokens=200,
            max_total_tokens=8000,
            execution_budget_ms=120000,
        ),
    )


@pytest.mark.asyncio
async def test_context_pipeline_user_memory_injection_and_mismatch() -> None:
    prompt = "请生成有来源摘要"
    ctx_profile = ContextProfile(
        summary_prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )
    now = datetime.now(UTC)
    entries = (UserMemorySnapshotEntry(memory_id="mem_01", text="不要推荐含花生的食物"),)
    snap = UserMemorySnapshot(
        run_id="run-current",
        constraints=entries,
        preferences=(),
        content_hash=snapshot_content_hash(entries, ()),
        captured_at=now,
    )
    mem_store = _StubUserMemoryStore(snap)

    async def _no_summarize(
        run: ClaimedRun, owner: str, msgs: JsonSnapshot, purpose: ModelCallPurpose
    ) -> ModelResult:
        raise AssertionError("不应触发摘要")

    # 1. 画像不匹配必须返回 409 USER_MEMORY_PROFILE_MISMATCH
    user_mem_run = _claimed_run(
        context_profile=ctx_profile,
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )
    pipeline_without_store = ContextPipeline(
        _StubContextSource(()),
        _StubArtifactProjector(),
        _no_summarize,
        _exec_profile(),
        ctx_profile,
        prompt,
        user_memory=None,
    )
    raw = JsonSnapshot.capture(
        [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "今天吃什么？"},
        ]
    )
    with pytest.raises(RuntimeFault) as exc_info:
        await pipeline_without_store.build(user_mem_run, "worker-1", raw, JsonSnapshot.capture([]))
    assert exc_info.value.code == "USER_MEMORY_PROFILE_MISMATCH"
    assert exc_info.value.status == 409

    # 2. 正常注入：位于 system 之后、current 之前
    pipeline = ContextPipeline(
        _StubContextSource(()),
        _StubArtifactProjector(),
        _no_summarize,
        _exec_profile(),
        ctx_profile,
        prompt,
        user_memory=cast(Any, mem_store),
    )
    built = await pipeline.build(user_mem_run, "worker-1", raw, JsonSnapshot.capture([]))
    msgs = built.messages.as_object_array()
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": canonical_json(snap.to_context_payload())}
    assert msgs[2] == {"role": "user", "content": "今天吃什么？"}
    assert mem_store.capture_calls == 1

    # 3. 空快照不插入档案块
    empty_snap = UserMemorySnapshot(
        run_id="run-current",
        constraints=(),
        preferences=(),
        content_hash=snapshot_content_hash((), ()),
        captured_at=now,
    )
    empty_pipeline = ContextPipeline(
        _StubContextSource(()),
        _StubArtifactProjector(),
        _no_summarize,
        _exec_profile(),
        ctx_profile,
        prompt,
        user_memory=cast(Any, _StubUserMemoryStore(empty_snap)),
    )
    built_empty = await empty_pipeline.build(user_mem_run, "worker-1", raw, JsonSnapshot.capture([]))
    assert len(built_empty.messages.as_object_array()) == 2

    # 4. 最小上下文（含档案块）超硬上限直接返回 CONTEXT_BUDGET_EXCEEDED，不丢弃约束
    tight_pipeline = ContextPipeline(
        _StubContextSource(()),
        _StubArtifactProjector(),
        _no_summarize,
        _exec_profile(max_input_tokens=10),
        ctx_profile,
        prompt,
        user_memory=cast(Any, mem_store),
    )
    with pytest.raises(RuntimeFault) as exc_info:
        await tight_pipeline.build(user_mem_run, "worker-1", raw, JsonSnapshot.capture([]))
    assert exc_info.value.code == "CONTEXT_BUDGET_EXCEEDED"


@pytest.mark.asyncio
async def test_context_pipeline_summary_path_preserves_memory_block_and_source_hash() -> None:
    prompt = "请生成有来源摘要"
    ctx_profile = ContextProfile(
        soft_limit_percent=1,
        keep_tail_turns=1,
        summary_prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )
    turns = (
        ContextTurn(
            run_id="run-1",
            revision=1,
            messages=JsonSnapshot.capture(
                [
                    {"role": "user", "content": "历史问题一" * 10},
                    {"role": "assistant", "content": "历史回答一" * 10},
                ]
            ),
        ),
        ContextTurn(
            run_id="run-2",
            revision=2,
            messages=JsonSnapshot.capture(
                [
                    {"role": "user", "content": "历史问题二"},
                    {"role": "assistant", "content": "历史回答二"},
                ]
            ),
        ),
    )
    now = datetime.now(UTC)
    entries = (UserMemorySnapshotEntry(memory_id="mem_01", text="绝对不要推荐花生"),)
    snap = UserMemorySnapshot(
        run_id="run-current",
        constraints=entries,
        preferences=(),
        content_hash=snapshot_content_hash(entries, ()),
        captured_at=now,
    )
    captured_purposes: list[ModelCallPurpose] = []
    captured_inputs: list[JsonSnapshot] = []

    async def _summarize(
        run: ClaimedRun, owner: str, msgs: JsonSnapshot, purpose: ModelCallPurpose
    ) -> ModelResult:
        captured_purposes.append(purpose)
        captured_inputs.append(msgs)
        return ModelResult(
            model="qwen-tool-model@1",
            content=json.dumps({"summary": "历史讨论了问题一"}),
            tool_calls=JsonSnapshot.capture([]),
            finish_reason="stop",
            request_id=None,
            usage=ModelUsage(input_tokens=20, output_tokens=10),
            model_call_id="mc-1",
            model_attempt_id="ma-1",
            request_fingerprint="f" * 64,
        )

    run = _claimed_run(
        context_profile=ctx_profile,
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
        turns=turns,
    )
    raw = JsonSnapshot.capture(
        [
            {"role": "system", "content": "你是助手"},
            *run.history.as_object_array(),
            {"role": "user", "content": "今天吃什么？"},
        ]
    )
    pipeline = ContextPipeline(
        _StubContextSource(turns),
        _StubArtifactProjector(),
        _summarize,
        _exec_profile(max_input_tokens=4000),
        ctx_profile,
        prompt,
        user_memory=cast(Any, _StubUserMemoryStore(snap)),
    )
    built = await pipeline.build(run, "worker-1", raw, JsonSnapshot.capture([]))
    assert len(captured_purposes) == 1
    assert captured_purposes[0].covered_turn_ids == ("run-1",)
    assert captured_purposes[0].source_hash == source_hash(2, turns[:1])
    assert "user_memory" not in captured_inputs[0].canonical_text

    msgs = built.messages.as_object_array()
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": canonical_json(snap.to_context_payload())}
    assert "context_summary_data" in str(msgs[2]["content"])


class _StubApiStore:
    def __init__(self) -> None:
        self.admit_reads = 0

    async def admit_read(self, actor: Principal) -> None:
        self.admit_reads += 1


class _StubApiUserMemory:
    def __init__(self) -> None:
        now = datetime.now(UTC)
        digest = memory_content_hash(
            tenant_id="t1",
            subject_id="u1",
            application_id="app1",
            kind="constraint",
            item_key="diet.peanut",
            text="不吃花生",
            source_kind="user_api",
        )
        self.active_item = UserMemoryItem(
            memory_id="mem_01",
            kind="constraint",
            item_key="diet.peanut",
            text="不吃花生",
            content_hash=digest,
            source_kind="user_api",
            revision=1,
            state="active",
            created_at=now,
            updated_at=now,
        )
        self.deleted_item = UserMemoryItem(
            memory_id="mem_01",
            kind="constraint",
            item_key="diet.peanut",
            text=None,
            content_hash=digest,
            source_kind="user_api",
            revision=2,
            state="deleted",
            created_at=now,
            updated_at=now,
            deleted_at=now,
            purged_at=now,
        )
        self.pending_proposal = UserMemoryProposal(
            proposal_id="mprop_01",
            run_id="run-1",
            session_id="sess-1",
            operation_id="mem-op-1",
            logical_call_id="call-1",
            kind="preference",
            item_key="style.short",
            text="简短回答",
            state="pending",
            expires_at=now + timedelta(minutes=15),
            created_at=now,
        )
        self.confirmed_proposal = self.pending_proposal.model_copy(
            update={"state": "confirmed", "memory_id": "mem_01", "decided_at": now}
        )
        self.rejected_proposal = self.pending_proposal.model_copy(
            update={"state": "rejected", "text": None, "decided_at": now, "purged_at": now}
        )
        self.last_principal: Principal | None = None

    async def list_active(
        self, principal: Principal, kind: str | None = None
    ) -> tuple[UserMemoryItem, ...]:
        self.last_principal = principal
        return (self.active_item,)

    async def create(
        self, principal: Principal, request: CreateUserMemoryRequest
    ) -> UserMemoryItem:
        self.last_principal = principal
        return self.active_item

    async def update(
        self, principal: Principal, memory_id: str, request: UpdateUserMemoryRequest
    ) -> UserMemoryItem:
        self.last_principal = principal
        return self.active_item.model_copy(update={"text": request.text, "revision": 2})

    async def delete(
        self, principal: Principal, memory_id: str, request: Any
    ) -> UserMemoryItem:
        self.last_principal = principal
        return self.deleted_item

    async def list_proposals(
        self,
        principal: Principal,
        *,
        state: str | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[UserMemoryProposal, ...]:
        self.last_principal = principal
        return (self.pending_proposal,)

    async def confirm(
        self, principal: Principal, proposal_id: str, request: Any
    ) -> tuple[UserMemoryProposal, UserMemoryItem]:
        self.last_principal = principal
        return self.confirmed_proposal, self.active_item

    async def reject(self, principal: Principal, proposal_id: str) -> UserMemoryProposal:
        self.last_principal = principal
        return self.rejected_proposal


def test_user_memory_http_routes_uninstalled_and_installed() -> None:
    actor = Principal(tenant_id="t1", subject_id="u1", application_id="app1")
    store = _StubApiStore()

    # 1. 未安装时 7 个路由全部返回 503 USER_MEMORY_NOT_INSTALLED
    app_off = create_app(cast(Any, store), lambda _: actor, user_memory=None)
    client_off = TestClient(app_off)
    for method, url, payload in (
        ("GET", "/api/v1/user-memory", None),
        (
            "POST",
            "/api/v1/user-memory",
            {"kind": "constraint", "text": "不吃花生", "idempotency_key": "k1"},
        ),
        (
            "PATCH",
            "/api/v1/user-memory/mem_01",
            {"expected_revision": 1, "text": "严格不吃花生"},
        ),
        ("DELETE", "/api/v1/user-memory/mem_01", {"expected_revision": 1}),
        ("GET", "/api/v1/user-memory/proposals", None),
        (
            "POST",
            "/api/v1/user-memory/proposals/mprop_01/confirmation",
            {"idempotency_key": "c1"},
        ),
        ("POST", "/api/v1/user-memory/proposals/mprop_01/rejection", None),
    ):
        resp = client_off.request(method, url, json=payload)
        assert resp.status_code == 503
        assert resp.json() == {"code": "USER_MEMORY_NOT_INSTALLED"}

    # 2. 已安装时 7 个路由正常工作、鉴权范围来自 Principal、带 no-store 且 422 不回显原始输入
    mem = _StubApiUserMemory()
    app_on = create_app(cast(Any, store), lambda _: actor, user_memory=cast(Any, mem))
    client_on = TestClient(app_on)

    r_list = client_on.get("/api/v1/user-memory", params={"kind": "constraint"})
    assert r_list.status_code == 200
    assert r_list.headers["Cache-Control"] == "no-store"
    assert r_list.json()["items"][0]["memory_id"] == "mem_01"
    assert store.admit_reads == 1

    r_create = client_on.post(
        "/api/v1/user-memory",
        json={"kind": "constraint", "text": "不吃花生", "idempotency_key": "k1"},
    )
    assert r_create.status_code == 201
    assert r_create.headers["Cache-Control"] == "no-store"
    assert mem.last_principal == actor

    # body 携带非法额外字段 tenant_id 必须被拒绝且不回显敏感值
    r_bad = client_on.post(
        "/api/v1/user-memory",
        json={
            "kind": "constraint",
            "text": "secret-should-not-echo",
            "idempotency_key": "k2",
            "tenant_id": "evil-tenant",
        },
    )
    assert r_bad.status_code == 422
    assert r_bad.json()["code"] == "INVALID_REQUEST"
    assert "secret-should-not-echo" not in r_bad.text
    assert "evil-tenant" not in r_bad.text

    r_patch = client_on.patch(
        "/api/v1/user-memory/mem_01",
        json={"expected_revision": 1, "text": "严格不吃花生"},
    )
    assert r_patch.status_code == 200
    assert r_patch.headers["Cache-Control"] == "no-store"
    assert r_patch.json()["revision"] == 2

    r_delete = client_on.request(
        "DELETE", "/api/v1/user-memory/mem_01", json={"expected_revision": 2}
    )
    assert r_delete.status_code == 200
    assert r_delete.headers["Cache-Control"] == "no-store"
    assert r_delete.json()["state"] == "deleted"
    assert r_delete.json()["text"] is None

    r_props = client_on.get(
        "/api/v1/user-memory/proposals", params={"state": "pending", "run_id": "run-1"}
    )
    assert r_props.status_code == 200
    assert r_props.headers["Cache-Control"] == "no-store"
    assert r_props.json()["items"][0]["proposal_id"] == "mprop_01"
    assert store.admit_reads == 2

    r_confirm = client_on.post(
        "/api/v1/user-memory/proposals/mprop_01/confirmation",
        json={"idempotency_key": "c1"},
    )
    assert r_confirm.status_code == 201
    assert r_confirm.headers["Cache-Control"] == "no-store"
    assert r_confirm.json()["proposal"]["state"] == "confirmed"
    assert r_confirm.json()["item"]["memory_id"] == "mem_01"

    r_reject = client_on.post("/api/v1/user-memory/proposals/mprop_01/rejection")
    assert r_reject.status_code == 200
    assert r_reject.headers["Cache-Control"] == "no-store"
    assert r_reject.json()["state"] == "rejected"
    assert r_reject.json()["text"] is None

    # 单条 >200 字允许进入仓储层由 USER_MEMORY_LIMIT_EXCEEDED 精确拦截，不被 Pydantic 遮蔽成 INVALID_REQUEST
    long_req = CreateUserMemoryRequest(kind="constraint", text="字" * 201, idempotency_key="k-long")
    assert len(long_req.text) == 201


@pytest.mark.asyncio
async def test_context_pipeline_authorize_checks_source_before_snapshot() -> None:
    prompt = "请生成有来源摘要"
    ctx_profile = ContextProfile(
        summary_prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )

    class _FailingSource:
        async def load(
            self, run: ClaimedRun, owner: str, profile: ContextProfile
        ) -> ContextSnapshot:
            raise RuntimeFault("EXECUTION_AUTHORITY_REVOKED", 403)

    now = datetime.now(UTC)
    snap = UserMemorySnapshot(
        run_id="run-current",
        constraints=(),
        preferences=(),
        content_hash=snapshot_content_hash((), ()),
        captured_at=now,
    )
    mem_store = _StubUserMemoryStore(snap)

    async def _no_summarize(
        run: ClaimedRun, owner: str, msgs: JsonSnapshot, purpose: ModelCallPurpose
    ) -> ModelResult:
        raise AssertionError("不应触发摘要")

    pipeline = ContextPipeline(
        _FailingSource(),
        _StubArtifactProjector(),
        _no_summarize,
        _exec_profile(),
        ctx_profile,
        prompt,
        user_memory=cast(Any, mem_store),
    )
    run = _claimed_run(
        context_profile=ctx_profile,
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )
    with pytest.raises(RuntimeFault) as exc_info:
        await pipeline.authorize(run, "worker-1")
    assert exc_info.value.code == "EXECUTION_AUTHORITY_REVOKED"
    assert mem_store.capture_calls == 0


def test_api_lifespan_runs_optional_schema_check() -> None:
    actor = Principal(tenant_id="t1", subject_id="u1", application_id="app1")
    called = False

    async def _require_schema() -> None:
        nonlocal called
        called = True
        raise RuntimeFault("USER_MEMORY_SCHEMA_NOT_INSTALLED", 503)

    app = create_app(
        cast(Any, _StubApiStore()),
        lambda _: actor,
        user_memory=cast(Any, _StubApiUserMemory()),
        require_optional_schema=_require_schema,
    )
    with pytest.raises(RuntimeFault) as exc_info:
        with TestClient(app):
            pass
    assert called is True
    assert exc_info.value.code == "USER_MEMORY_SCHEMA_NOT_INSTALLED"


def test_effect_propose_registry_isolation_and_input_validation() -> None:
    propose_entry = registered_user_memory_propose()
    propose_spec = ToolSpec.model_validate(propose_entry.spec.as_object())
    assert propose_spec.effect == Effect.PROPOSE

    # validate_user_memory_entries 接受 Effect.PROPOSE，拒绝非 PROPOSE
    indexed = validate_user_memory_entries((propose_entry,))
    assert USER_MEMORY_PROPOSE_TOOL_NAME in indexed

    read_spec = ToolSpec(
        name="fake_read",
        version="1",
        handler_ref="test.read@1",
        effect=Effect.READ,
        input_schema=UserMemoryProposeInput.model_json_schema(),
        output_schema=UserMemoryProposeOutput.model_json_schema(),
        authorization_policy_ref="test@1",
        timeout_ms=1000,
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )
    with pytest.raises(ValueError):
        validate_user_memory_entries(
            (
                RegisteredMemoryProposal(
                    spec=JsonSnapshot.capture(read_spec.model_dump(mode="json")),
                    input_type=UserMemoryProposeInput,
                    output_type=UserMemoryProposeOutput,
                    authorize=lambda actor, args: True,
                ),
            )
        )

    # WriteRegistry 与 validate_read_entries 均不接受 Effect.PROPOSE
    async def _noop_read(actor: Principal, args: dict[str, Any]) -> Any:
        return {}

    with pytest.raises(ValueError):
        validate_read_entries(
            (
                RegisteredRead(
                    spec=propose_entry.spec,
                    input_type=propose_entry.input_type,
                    output_type=propose_entry.output_type,
                    handler=_noop_read,
                    authorize=lambda actor, args: True,
                ),
            )
        )
    with pytest.raises(ValueError):
        WriteRegistry(
            (
                RegisteredWrite(
                    spec=propose_entry.spec,
                    input_type=propose_entry.input_type,
                    output_type=propose_entry.output_type,
                    handler=cast(Any, object()),
                    authorize=lambda actor, args: True,
                    action_identity=lambda args: "id",
                ),
            )
        )

    # 入参禁止空白、超 200 字或透传范围字段
    with pytest.raises(ValidationError):
        UserMemoryProposeInput(kind="constraint", text="   ")
    with pytest.raises(ValidationError):
        UserMemoryProposeInput(kind="constraint", text="字" * 201)
    with pytest.raises(ValidationError):
        UserMemoryProposeInput.model_validate(
            {"kind": "constraint", "text": "少盐", "tenant_id": "t-hack"}
        )


@pytest.mark.asyncio
async def test_agent_engine_dispatches_user_memory_propose_and_masks_errors() -> None:
    from agent_runtime.contracts.state import ValidationReport

    propose_entry = registered_user_memory_propose()
    binding = user_memory_propose_binding()
    now = datetime.now(UTC)

    spec = AgentSpec(
        agent_id="assistant",
        release_id="assistant-dev@1",
        graph_template="bounded_tool_agent",
        graph_version="create-agent-governed@1",
        prompt_ref="assistant/system@1",
        model_profile_ref="qwen-tool-model@1",
        allowed_tools=(binding,),
        policy_profile_ref="core-read-only@1",
        budget_profile_ref="bounded-estimate-standard@1",
        memory_profile_ref="user-memory@1",
        evaluation_profile_ref="core-regression@1",
        completion_validator_ref="core.default-completion@1",
        timeout_profile_ref="standard-interactive@1",
        stream_profile_ref="answer-no-retry-after-publish@1",
    )
    manifest = ReleaseManifest(
        spec=spec,
        source_revision="test-rev",
        source_tree_hash="a" * 64,
        dependency_lock_hash="b" * 64,
        prompt_hash="c" * 64,
        tool_schema_hashes={
            f"{binding.name}@{binding.version}": propose_entry.spec.content_hash
        },
        model_profile=JsonSnapshot.capture({"model": "test"}),
        profiles=JsonSnapshot.capture(
            {"context_boundary": UserMemoryProfile().model_dump(mode="json")}
        ),
        environment_profile_hash="d" * 64,
    )
    run = ClaimedRun(
        run_id="run-prop-1",
        session_id="sess-prop-1",
        principal=Principal(
            tenant_id="t1",
            subject_id="u1",
            application_id="app1",
            roles=frozenset({"user"}),
        ),
        request=RunRequest(
            request_id="req-prop-1",
            message="请记住我不吃香菜",
            expected_revision=0,
        ),
        manifest=manifest,
        history=JsonSnapshot.capture([]),
        execution_deadline=now + timedelta(minutes=5),
    )

    staged_calls: list[dict[str, Any]] = []
    fail_mode: list[str] = []

    class _StubProposalStore:
        async def stage_proposal(
            self,
            claimed_run: ClaimedRun,
            owner: str,
            operation_id: str,
            logical_call_id: str,
            kind: str,
            text: str,
            item_key: str | None = None,
        ) -> UserMemoryProposal:
            if fail_mode and fail_mode[0] == "db_error":
                raise RuntimeError("sensitive psycopg detail: password=secret")
            staged_calls.append(
                {
                    "run_id": claimed_run.run_id,
                    "owner": owner,
                    "operation_id": operation_id,
                    "logical_call_id": logical_call_id,
                    "kind": kind,
                    "text": text,
                    "item_key": item_key,
                }
            )
            return UserMemoryProposal(
                proposal_id="mprop_01",
                run_id=claimed_run.run_id,
                session_id=claimed_run.session_id,
                operation_id=operation_id,
                logical_call_id=logical_call_id,
                kind=cast(Any, kind),
                item_key=item_key,
                text=text,
                state="pending",
                expires_at=now + timedelta(seconds=900),
                created_at=now,
            )

    class _StubLedger:
        async def candidate_for_run(self, principal: Principal, run_id: str) -> None:
            return None

    class _StubGateway:
        def __init__(self) -> None:
            self.step = 0
            self.seen_tool_messages: list[Any] = []

        async def complete(
            self,
            claimed_run: ClaimedRun,
            owner: str,
            messages: JsonSnapshot,
            tools: JsonSnapshot,
        ) -> ModelResult:
            self.step += 1
            if self.step == 1:
                tool_names = [
                    item["function"]["name"]
                    for item in tools.as_object_array()
                    if isinstance(item.get("function"), dict)
                ]
                assert USER_MEMORY_PROPOSE_TOOL_NAME in tool_names
                return ModelResult(
                    model="stub-model",
                    request_id="req-m1",
                    request_fingerprint="a" * 64,
                    model_call_id="mc-1",
                    model_attempt_id="ma-1",
                    draft_id="draft-1",
                    content="",
                    tool_calls=JsonSnapshot.capture(
                        [
                            {
                                "id": "tc-1",
                                "type": "function",
                                "function": {
                                    "name": USER_MEMORY_PROPOSE_TOOL_NAME,
                                    "arguments": canonical_json(
                                        {
                                            "kind": "constraint",
                                            "text": "不要放香菜",
                                            "item_key": "diet.coriander",
                                        }
                                    ),
                                },
                            }
                        ]
                    ),
                    usage=ModelUsage(input_tokens=10, output_tokens=5),
                    finish_reason="tool_calls",
                )
            self.seen_tool_messages.extend(messages.as_object_array())
            return ModelResult(
                model="stub-model",
                request_id="req-m2",
                request_fingerprint="b" * 64,
                model_call_id="mc-2",
                model_attempt_id="ma-2",
                draft_id="draft-2",
                content=canonical_json(
                    {
                        "answer": "已为你提交禁忌提议，请确认。",
                        "answer_kind": "answer",
                        "task_outcome": "achieved",
                        "evidence_refs": [],
                    }
                ),
                tool_calls=JsonSnapshot.capture([]),
                usage=ModelUsage(input_tokens=20, output_tokens=10),
                finish_reason="stop",
            )

    async def _validate(claimed_run: ClaimedRun, candidate: Any) -> ValidationReport:
        return ValidationReport(
            validator_ref=claimed_run.manifest.spec.completion_validator_ref,
            input_hash=canonical_hash(candidate.validation_input()),
            verdict="pass",
            checks={"ok": True},
            checked_at=now,
        )

    coordinator = UserMemoryCoordinator(cast(Any, _StubProposalStore()), (propose_entry,))
    reads = ReadCoordinator(cast(Any, _StubLedger()), ())
    gateway = _StubGateway()
    engine = AgentEngine(
        cast(Any, _StubLedger()),
        cast(Any, gateway),
        reads,
        None,
        MemorySaver(),
        "worker-1",
        {manifest.spec.release_id: manifest},
        {manifest.spec.release_id: "system prompt"},
        _validate,
        user_memory=coordinator,
    )

    candidate = await engine.execute(run)
    assert candidate.answer == "已为你提交禁忌提议，请确认。"
    assert len(staged_calls) == 1
    assert staged_calls[0]["operation_id"].startswith("mem-")
    assert staged_calls[0]["kind"] == "constraint"
    assert staged_calls[0]["text"] == "不要放香菜"
    assert staged_calls[0]["item_key"] == "diet.coriander"
    tool_msgs = [m for m in gateway.seen_tool_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    parsed_tool_content = json.loads(tool_msgs[0]["content"])
    assert parsed_tool_content["data"]["proposal_id"] == "mprop_01"
    assert parsed_tool_content["data"]["state"] == "pending"

    # 未知数据库异常必须被 AgentEngine 转换为 GovernanceBlocked 且不泄露原始错误信息
    fail_mode.append("db_error")
    gateway_fail = _StubGateway()
    engine_fail = AgentEngine(
        cast(Any, _StubLedger()),
        cast(Any, gateway_fail),
        reads,
        None,
        MemorySaver(),
        "worker-1",
        {manifest.spec.release_id: manifest},
        {manifest.spec.release_id: "system prompt"},
        _validate,
        user_memory=coordinator,
    )
    run_fail = run.model_copy(update={"run_id": "run-prop-fail"})
    with pytest.raises(GovernanceBlocked) as exc_info:
        await engine_fail.execute(run_fail)
    assert exc_info.value.code == "TOOL_GOVERNANCE_FAILED"
    assert "password=secret" not in str(exc_info.value)


def test_require_query_ignores_non_knowledge_tools() -> None:
    from agent_runtime.knowledge.retrieval import require_query

    run = _claimed_run(
        context_profile=ContextProfile(
            summary_prompt_hash=hashlib.sha256(b"prompt").hexdigest()
        ),
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )
    spec = ToolSpec.model_validate(registered_user_memory_propose().spec.as_object())
    require_query(run, spec, {"kind": "constraint", "text": "少盐"})


@pytest.mark.asyncio
async def test_activation_rejects_uninstalled_user_memory_profile() -> None:
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from agent_runtime.adapters.postgres.activation import PostgresReleaseActivation
    from agent_runtime.contracts.activation import ActivationRequest

    manifest = _manifest(
        memory_profile_ref="user-memory@1",
        context_boundary=UserMemoryProfile().model_dump(mode="json"),
    )
    actor = Principal(
        tenant_id="t1",
        subject_id="publisher-1",
        application_id="app1",
        roles=frozenset({"publisher"}),
        resource_scopes=frozenset({"agent:assistant:publish"}),
    )

    class _Store:
        @asynccontextmanager
        async def _transaction(self) -> AsyncIterator[object]:
            yield object()

        async def _admit(self, conn: object, principal: Principal) -> None:
            return None

        async def _release(
            self, conn: object, principal: Principal, release_id: str
        ) -> dict[str, object]:
            return {
                "manifest": manifest.model_dump(mode="json"),
                "agent_id": manifest.spec.agent_id,
                "manifest_hash": manifest.content_hash(),
            }

    activation = PostgresReleaseActivation(
        cast(Any, _Store()),
        Path("."),
        lambda release: cast(Any, None),
        lambda principal: principal,
        user_memory_enabled=False,
    )
    with pytest.raises(RuntimeFault) as exc_info:
        await activation.activate(
            actor,
            manifest.spec.agent_id,
            ActivationRequest(
                release_id=manifest.spec.release_id,
                manifest_hash=manifest.content_hash(),
                report_hash="e" * 64,
                expected_active_release_id=None,
            ),
        )
    assert exc_info.value.code == "USER_MEMORY_NOT_INSTALLED"
    assert exc_info.value.status == 503

