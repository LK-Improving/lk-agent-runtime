"""针对代码审查修复项与真实 DevelopmentAssembly 多 Agent 装配的回归测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any, cast

import pytest
from agent_runtime.adapters.postgres.activation import PostgresReleaseActivation
from agent_runtime.bootstrap import assembly as assembly_module
from agent_runtime.bootstrap import execution as execution_module
from agent_runtime.bootstrap import versioning as versioning_module
from agent_runtime.bootstrap.assembly import (
    DevelopmentAssembly,
    SharedRuntimeAssembly,
    WorkerExecutionAssembly,
    build_api_assembly,
    inspect_dependencies,
)
from agent_runtime.bootstrap.providers import ModelRuntime
from agent_runtime.bootstrap.server import application
from agent_runtime.context import pipeline as context_pipeline_module
from agent_runtime.contracts.execution import ExecutionProfile
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.models import ResolvedModelRoute
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import BudgetProfile
from agent_runtime.contracts.runtime import Principal, RuntimeFault, RunView
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.state import ReconciliationConclusion
from agent_runtime.contracts.writes import (
    ReconcileRequest,
    ReconciliationPermit,
    WriteOperation,
)
from agent_runtime.graphs import agent as agent_graph_module
from agent_runtime.runtime import models as runtime_models_module
from agent_runtime.tools import reads as tools_reads_module

from domains.ticket_demo.tools import (
    CreateTicketWriteHandler,
    TicketStore,
    registered_create_ticket,
)


def _stub_model_runtime(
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


def _configure_assembly_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """隔离宿主机 .env 覆盖项，统一装配测试环境变量。"""
    identities = tmp_path / "dev-identities.json"
    identities.write_text(
        '{"dev-token-0123456789abcdef0123456789abcdef": {"tenant_id": "t1", "subject_id": "u1", "application_id": "a1", "roles": ["user"]}}',
        encoding="utf-8",
    )
    for key, value in {
        "AGENT_RUNTIME_DATABASE_DSN": "postgresql://demo:demo@localhost:5432/demo",
        "AGENT_RUNTIME_ENVIRONMENT": "development",
        "AGENT_RUNTIME_AUTH_MODE": "development",
        "AGENT_RUNTIME_DEV_IDENTITY_FILE": str(identities),
        "AGENT_RUNTIME_AGENT_PROFILES": "assistant,ticket_demo",
        "AGENT_RUNTIME_RAG_ENABLED": "false",
        "AGENT_RUNTIME_PLUGIN_MODULES": (
            "domains.assistant.plugin:plugin,domains.ticket_demo.plugin:plugin"
        ),
        "AGENT_RUNTIME_ADMISSION_PROFILE_FILE": "",
        "AGENT_RUNTIME_RETENTION_PROFILE_FILE": "",
        "AGENT_RUNTIME_ACTIVATION_DIRECTORY": "",
        "AGENT_RUNTIME_LANGFUSE_ENABLED": "false",
        "AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(assembly_module, "load_model_runtime", _stub_model_runtime)
    return Path.cwd().resolve()


@pytest.mark.asyncio
async def test_real_development_assembly_multi_agent_isolation_and_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """直接实例化 DevelopmentAssembly 验证多业务装配、工具隔离、版本观察与严格核对路由。"""
    root = _configure_assembly_env(tmp_path, monkeypatch)

    # 额外传入带相对路径 ./ 的同配置文件插件，验证路径归一化去重不会重复注册报错。
    dup_path_plugin = AgentPlugin(
        name="extra-ticket-guard",
        agent_id="ticket_demo",
        config_path="./config/agents/ticket_demo.json",
    )
    assembly = DevelopmentAssembly(
        root,
        owner="test-owner",
        checkpointer=None,
        plugins=(dup_path_plugin,),
    )

    assert assembly.registry.agent_ids == ("assistant", "ticket_demo")
    assert set(assembly.manifests) == {"assistant", "ticket_demo"}

    # 工具隔离断言：assistant 只有 lookup_faq + read_artifact 且无写协调器；ticket_demo 有 get_ticket + create_ticket。
    assistant_bundle = assembly.registry.get("assistant")
    ticket_bundle = assembly.registry.get("ticket_demo")
    assert set(assistant_bundle.reads.entries) == {"lookup_faq", "read_artifact"}
    assert assistant_bundle.writes is None
    assert set(ticket_bundle.reads.entries) == {"get_ticket", "read_artifact"}
    assert ticket_bundle.writes is not None
    assert ticket_bundle.writes.registry.get("create_ticket") is not None

    # engine_for 支持按 agent_id 获取，未知 agent_id 显式报错。
    assert assembly.engine_for("ticket_demo") is ticket_bundle.engine
    with pytest.raises(RuntimeFault) as unknown_err:
        assembly.engine_for("nonexistent")
    assert unknown_err.value.code == "AGENT_NOT_REGISTERED"

    # assert_compatible 与 observe_execution_version 对两个 Agent 均独立生效且无漂移。
    for manifest in assembly.registry.manifests:
        assembly.assert_compatible(manifest)
        observed = assembly.observe_execution_version(manifest)
        assert observed.differences(manifest) == ()

    # reconcile 严格路由验证：历史版本 release_id 未命中 _release_to_agent 时，查 release_for_run 路由到 ticket_demo。
    actor = Principal(tenant_id="t1", subject_id="u1", application_id="a1")
    digest = "b" * 64

    async def _fake_get_run(_actor: Principal, run_id: str) -> RunView:
        return RunView(
            run_id=run_id,
            session_id="sess-old",
            status="reconciling",
            revision=2,
            release_id="ticket_demo-historical@0",
            manifest_hash=digest,
            environment_profile_hash=digest,
            cancel_requested=False,
            recovery_required=False,
            created_at=datetime.now(UTC),
        )

    async def _fake_release_for_run(_actor: Principal, run_id: str) -> Any:
        if run_id == "run-old-ticket":
            return ticket_bundle.manifest
        return assistant_bundle.manifest.model_copy(
            update={"spec": assistant_bundle.manifest.spec.model_copy(update={"agent_id": "removed_biz"})}
        )

    reconciled_runs: list[str] = []

    async def _fake_ticket_reconcile(
        _actor: Principal, run_id: str, _req: ReconcileRequest
    ) -> WriteOperation:
        reconciled_runs.append(run_id)
        return cast(WriteOperation, object())

    monkeypatch.setattr(assembly.store, "get_run", _fake_get_run)
    monkeypatch.setattr(assembly.store, "release_for_run", _fake_release_for_run)
    monkeypatch.setattr(ticket_bundle.writes, "reconcile", _fake_ticket_reconcile)

    req = ReconcileRequest(request_id="rec-1", operation_id="op-1")
    await assembly.reconcile(actor, "run-old-ticket", req)
    assert reconciled_runs == ["run-old-ticket"]

    # 未知 Agent 的历史 Run 必须抛 AGENT_NOT_REGISTERED，严禁静默回退到主 Agent。
    with pytest.raises(RuntimeFault) as missing_agent:
        await assembly.reconcile(actor, "run-removed-biz", req)
    assert missing_agent.value.code == "AGENT_NOT_REGISTERED"


def test_activation_directory_supports_multi_agent_and_flat_layout(tmp_path: Path) -> None:
    """验证 PostgresReleaseActivation 优先使用 {dir}/{agent_id}/ 并兼容单 Agent 平面目录。"""
    ticket_dir = tmp_path / "ticket_demo"
    ticket_dir.mkdir()
    (ticket_dir / "policy.json").write_text("{}", encoding="utf-8")

    activation = PostgresReleaseActivation(
        cast(Any, None), tmp_path, cast(Any, None), cast(Any, None)
    )
    assert activation._resolve_directory("ticket_demo") == ticket_dir
    assert activation._resolve_directory("assistant") == tmp_path


@pytest.mark.asyncio
async def test_ticket_demo_reconcile_is_conservative_by_default() -> None:
    """跨进程默认模式下，内存沙箱查不到记录时保守返回 still_unknown，不误报权威未执行。"""
    actor = Principal(tenant_id="t1", subject_id="u1", application_id="a1")
    entry = registered_create_ticket(TicketStore())
    args = JsonSnapshot.capture({"title": "test", "priority": "normal"})
    op = WriteOperation(
        operation_id="op-missing",
        run_id="run-1",
        logical_call_id="call-1",
        principal=actor,
        tool=entry.spec,
        arguments=args,
        action_key=canonical_hash({"title": "test"}),
        plan_hash=canonical_hash({"plan": "1"}),
        binding_hash=canonical_hash({"bind": "1"}),
        approval_id="appr-1",
        state="unknown",
    )
    permit = ReconciliationPermit(
        token="tok-1",
        operation=op,
        deadline_at=datetime.now(UTC) + timedelta(seconds=30),
    )

    conservative = await CreateTicketWriteHandler(TicketStore()).reconcile(permit)
    assert conservative.conclusion == ReconciliationConclusion.UNKNOWN
    assert conservative.authoritative_not_executed is False

    in_process = await CreateTicketWriteHandler(
        TicketStore(authoritative_in_process=True)
    ).reconcile(permit)
    assert in_process.conclusion == ReconciliationConclusion.NOT_EXECUTED
    assert in_process.authoritative_not_executed is True


@pytest.mark.asyncio
async def test_api_shared_assembly_separates_execution_components_and_preserves_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 API 共享装配不构造执行引擎/网关/流水线，且发布清单、版本校验与核对路由与 Worker 一致。"""
    root = _configure_assembly_env(tmp_path, monkeypatch)

    def _forbid_execution(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("API 启动路径不得装配 Worker 执行组件")

    # 同时在执行模块与源模块阻断所有 Worker 执行组件构造，验证 API 启动路径完全不触发执行装配。
    with monkeypatch.context() as forbid_ctx:
        forbid_ctx.setattr(assembly_module, "WorkerExecutionAssembly", _forbid_execution)
        forbid_ctx.setattr(execution_module, "AgentEngine", _forbid_execution)
        forbid_ctx.setattr(execution_module, "GovernedModelGateway", _forbid_execution)
        forbid_ctx.setattr(execution_module, "ContextPipeline", _forbid_execution)
        forbid_ctx.setattr(execution_module, "ReadCoordinator", _forbid_execution)
        forbid_ctx.setattr(agent_graph_module, "AgentEngine", _forbid_execution)
        forbid_ctx.setattr(runtime_models_module, "GovernedModelGateway", _forbid_execution)
        forbid_ctx.setattr(context_pipeline_module, "ContextPipeline", _forbid_execution)
        forbid_ctx.setattr(tools_reads_module, "ReadCoordinator", _forbid_execution)

        shared = build_api_assembly(root)
        assert isinstance(shared, SharedRuntimeAssembly)
        assert shared.agent_ids == ("assistant", "ticket_demo")
        assert shared.has_writes is True
        assert shared.store.installed_manifest_hashes == shared.releases.hashes
        assert shared.store.summary_authority is None
        assert shared.store.answer_authority is None
        assert shared.model_ready is True

        # API 组合根可直接构建 FastAPI 应用而不触发 Worker 执行组件构造。
        app = application()
        assert app.title == "LK Agent Runtime"

    for manifest in shared.release_manifests:
        shared.assert_compatible(manifest)
        observed = shared.observe_execution_version(manifest)
        assert observed.differences(manifest) == ()

    # API 侧 reconcile 路由验证：支持历史 release_id 回查、无写工具报未安装、未知 Agent 报未注册。
    actor = Principal(tenant_id="t1", subject_id="u1", application_id="a1")
    digest = "c" * 64
    assistant_manifest = shared.manifest_for("assistant")
    ticket_manifest = shared.manifest_for("ticket_demo")

    async def _fake_get_run(_actor: Principal, run_id: str) -> RunView:
        release_id = (
            assistant_manifest.spec.release_id
            if run_id == "run-assistant"
            else "ticket_demo-historical@0"
        )
        return RunView(
            run_id=run_id,
            session_id="sess-api",
            status="reconciling",
            revision=2,
            release_id=release_id,
            manifest_hash=digest,
            environment_profile_hash=digest,
            cancel_requested=False,
            recovery_required=False,
            created_at=datetime.now(UTC),
        )

    async def _fake_release_for_run(_actor: Principal, run_id: str) -> Any:
        if run_id == "run-old-ticket":
            return ticket_manifest
        return assistant_manifest.model_copy(
            update={"spec": assistant_manifest.spec.model_copy(update={"agent_id": "removed_biz"})}
        )

    reconciled_runs: list[str] = []

    async def _fake_ticket_reconcile(
        _actor: Principal, run_id: str, _req: ReconcileRequest
    ) -> WriteOperation:
        reconciled_runs.append(run_id)
        return cast(WriteOperation, object())

    monkeypatch.setattr(shared.store, "get_run", _fake_get_run)
    monkeypatch.setattr(shared.store, "release_for_run", _fake_release_for_run)
    monkeypatch.setattr(shared._reconcile_writes["ticket_demo"], "reconcile", _fake_ticket_reconcile)

    req = ReconcileRequest(request_id="rec-api-1", operation_id="op-api-1")
    await shared.reconcile(actor, "run-old-ticket", req)
    assert reconciled_runs == ["run-old-ticket"]

    with pytest.raises(RuntimeFault) as no_writes:
        await shared.reconcile(actor, "run-assistant", req)
    assert no_writes.value.code == "RECONCILIATION_ADAPTER_NOT_INSTALLED"

    with pytest.raises(RuntimeFault) as missing_agent:
        await shared.reconcile(actor, "run-removed-biz", req)
    assert missing_agent.value.code == "AGENT_NOT_REGISTERED"

    # 基于同一份共享配置构造 WorkerExecutionAssembly，验证清单哈希一致且仅此时安装执行钩子。
    worker_shared = build_api_assembly(root)
    execution = WorkerExecutionAssembly(worker_shared, owner="worker-1", checkpointer=None)
    assert worker_shared.store.summary_authority is not None
    assert worker_shared.store.summary_authority_ref == worker_shared.summary_commit_profile.version
    assert execution.registry.agent_ids == ("assistant", "ticket_demo")
    assert {
        agent_id: manifest.content_hash() for agent_id, manifest in shared.manifests.items()
    } == {
        bundle.agent_id: bundle.manifest.content_hash() for bundle in execution.registry.bundles
    }
    sentinel_cp = object()
    execution.attach_checkpointer(sentinel_cp)
    for agent_id in execution.registry.agent_ids:
        assert execution.engine_for(agent_id).checkpointer is sentinel_cp


def test_shared_assembly_rejects_multiple_validators_and_worker_failure_preserves_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证多 validator 插件在共享装配即快速失败，且 Worker 中途装配失败不污染 shared.store。"""
    root = _configure_assembly_env(tmp_path, monkeypatch)

    async def _dummy_validator(_run: Any, _candidate: Any) -> Any:
        raise AssertionError("不应实际执行")

    dup_validators = (
        AgentPlugin(name="validator-a", agent_id="assistant", validator=_dummy_validator),
        AgentPlugin(name="validator-b", agent_id="assistant", validator=_dummy_validator),
    )
    with pytest.raises(ValueError, match="仅允许注册一个自定义完成校验器插件"):
        build_api_assembly(root, plugins=dup_validators)

    shared = build_api_assembly(root)
    assert shared.store.summary_authority is None
    assert shared.store.summary_authority_ref is None
    assert shared.store.answer_authority is None
    assert shared.store.delegated_read_hashes == frozenset()

    original_assemble = WorkerExecutionAssembly._assemble_agent
    calls = 0

    def _fail_on_second(self: WorkerExecutionAssembly, record: Any, *, checkpointer: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("模拟第二个 Agent 装配失败")
        original_assemble(self, record, checkpointer=checkpointer)

    monkeypatch.setattr(WorkerExecutionAssembly, "_assemble_agent", _fail_on_second)
    with pytest.raises(RuntimeError, match="模拟第二个 Agent 装配失败"):
        WorkerExecutionAssembly(shared, owner="worker-fail", checkpointer=None)

    assert shared.store.summary_authority is None
    assert shared.store.summary_authority_ref is None
    assert shared.store.answer_authority is None
    assert shared.store.delegated_read_hashes == frozenset()


def test_inspect_dependencies_handles_missing_pymilvus_consistently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 inspect_dependencies(include_rag=True) 缺失 pymilvus 时与核心包语义一致。"""
    root = Path.cwd().resolve()
    real_version = versioning_module.version

    def _missing_pymilvus(name: str) -> str:
        if name == "pymilvus":
            raise PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(versioning_module, "version", _missing_pymilvus)
    snapshot = inspect_dependencies(root, include_rag=True)
    assert snapshot.installed["pymilvus"] == "not-installed"
    assert snapshot.dependencies_match is False


def test_legacy_schema_upgrade_helpers_handle_upgrade_and_conflicts() -> None:
    """验证存量 harness* Schema 升级辅助函数能够原地改名并在冲突时安全阻断。"""
    import asyncio

    from agent_runtime.bootstrap.checkpoints import _upgrade_legacy_checkpoint_schema
    from agent_runtime.bootstrap.migrate import _upgrade_legacy_core_schema
    from agent_runtime.bootstrap.migrate_retrieval import _upgrade_legacy_rag_schema

    class _FakeCursor:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self._rows = rows

        async def fetchall(self) -> list[tuple[Any, ...]]:
            return self._rows

        async def fetchone(self) -> tuple[Any, ...] | None:
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def __init__(self, responses: dict[str, list[tuple[Any, ...]]]) -> None:
            self.responses = responses
            self.executed: list[str] = []

        async def execute(self, sql: str, *_args: Any, **_kwargs: Any) -> _FakeCursor:
            compact = " ".join(sql.split())
            self.executed.append(compact)
            for prefix, rows in self.responses.items():
                if compact.startswith(prefix):
                    return _FakeCursor(rows)
            return _FakeCursor([])

    async def _exercise() -> None:
        core_conn = _FakeConn(
            {
                "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness', 'runtime')": [
                    ("harness",)
                ],
                "SELECT to_regclass('harness.schema_versions')": [("harness.schema_versions",)],
                "SELECT version FROM harness.schema_versions": [(1,)],
            }
        )
        await _upgrade_legacy_core_schema(core_conn)  # type: ignore[arg-type]
        assert "ALTER SCHEMA harness RENAME TO runtime" in core_conn.executed
        assert any("runtime.protect_artifact_content()" in s for s in core_conn.executed)

        conflict_core = _FakeConn(
            {
                "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness', 'runtime')": [
                    ("harness",),
                    ("runtime",),
                ]
            }
        )
        with pytest.raises(ValueError, match="同时存在"):
            await _upgrade_legacy_core_schema(conflict_core)  # type: ignore[arg-type]

        rag_conn = _FakeConn(
            {
                "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness_rag', 'runtime_rag')": [
                    ("harness_rag",)
                ],
                "SELECT 1 FROM pg_namespace WHERE nspname = 'runtime'": [(1,)],
                "SELECT to_regclass('harness_rag.schema_versions')": [
                    ("harness_rag.schema_versions",)
                ],
                "SELECT version FROM harness_rag.schema_versions": [(1,)],
            }
        )
        await _upgrade_legacy_rag_schema(rag_conn)  # type: ignore[arg-type]
        assert "ALTER SCHEMA harness_rag RENAME TO runtime_rag" in rag_conn.executed
        assert any("runtime_rag.protect_chunk_redaction()" in s for s in rag_conn.executed)

        ckpt_conn = _FakeConn(
            {
                "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness_checkpoint', 'runtime_checkpoint')": [
                    ("harness_checkpoint",)
                ],
                "SELECT to_regclass('runtime_checkpoint.checkpoints')": [
                    ("runtime_checkpoint.checkpoints",)
                ],
                "SELECT to_regclass('runtime_checkpoint.checkpoint_blobs')": [(None,)],
                "SELECT to_regclass('runtime_checkpoint.checkpoint_writes')": [
                    ("runtime_checkpoint.checkpoint_writes",)
                ],
            }
        )
        await _upgrade_legacy_checkpoint_schema(ckpt_conn)  # type: ignore[arg-type]
        assert "ALTER SCHEMA harness_checkpoint RENAME TO runtime_checkpoint" in ckpt_conn.executed
        assert sum(
            s.startswith("UPDATE runtime_checkpoint.") for s in ckpt_conn.executed
        ) == 2

    asyncio.run(_exercise())
