"""针对代码审查修复项与真实 DevelopmentAssembly 多 Agent 装配的回归测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from agent_runtime.adapters.postgres.activation import PostgresReleaseActivation
from agent_runtime.bootstrap import assembly as assembly_module
from agent_runtime.bootstrap.assembly import DevelopmentAssembly
from agent_runtime.bootstrap.providers import ModelRuntime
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


@pytest.mark.asyncio
async def test_real_development_assembly_multi_agent_isolation_and_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """直接实例化 DevelopmentAssembly 验证多业务装配、工具隔离、版本观察与严格核对路由。"""
    root = Path.cwd().resolve()
    identities = tmp_path / "dev-identities.json"
    identities.write_text(
        '{"dev-token-0123456789abcdef0123456789abcdef": {"tenant_id": "t1", "subject_id": "u1", "application_id": "a1", "roles": ["user"]}}',
        encoding="utf-8",
    )

    monkeypatch.setenv("HARNESS_DATABASE_DSN", "postgresql://demo:demo@localhost:5432/demo")
    monkeypatch.setenv("HARNESS_ENVIRONMENT", "development")
    monkeypatch.setenv("HARNESS_AUTH_MODE", "development")
    monkeypatch.setenv("HARNESS_DEV_IDENTITY_FILE", str(identities))
    monkeypatch.setenv("HARNESS_AGENT_PROFILES", "assistant,ticket_demo")
    monkeypatch.setenv("HARNESS_RAG_ENABLED", "false")
    monkeypatch.setenv(
        "HARNESS_PLUGIN_MODULES",
        "domains.assistant.plugin:plugin,domains.ticket_demo.plugin:plugin",
    )
    monkeypatch.setattr(assembly_module, "load_model_runtime", _stub_model_runtime)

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
