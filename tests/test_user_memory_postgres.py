"""用户长期记忆真实 PostgreSQL 集成测试。

显式设置 AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN 后才运行，且只允许指向本机专用隔离库
`agent_runtime_dual_business_test`。
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from agent_runtime.adapters.artifacts_postgres import PostgresArtifacts
from agent_runtime.adapters.context_postgres import PostgresContextSource
from agent_runtime.adapters.recovery_postgres import PostgresRecoveryStore
from agent_runtime.adapters.retention_postgres import PostgresRetention
from agent_runtime.adapters.user_memory_postgres import PostgresUserMemory
from agent_runtime.bootstrap.event_loop import run as run_pg
from agent_runtime.bootstrap.migrate_user_memory import migrate_user_memory
from agent_runtime.context.pipeline import ContextPipeline
from agent_runtime.contracts.artifacts import ArtifactProfile
from agent_runtime.contracts.context import ContextProfile, MemoryBoundaryProfile
from agent_runtime.contracts.execution import ExecutionProfile
from agent_runtime.contracts.hashing import canonical_hash, canonical_json
from agent_runtime.contracts.models import ResolvedModelRoute
from agent_runtime.contracts.release import BudgetProfile, ReleaseManifest
from agent_runtime.contracts.retention import CleanupRequest
from agent_runtime.contracts.runtime import (
    AdmissionProfile,
    EvaluationRequest,
    Principal,
    RunRequest,
    RuntimeFault,
    SessionRequest,
)
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, ToolBinding
from agent_runtime.contracts.user_memory import (
    ConfirmMemoryProposalRequest,
    CreateUserMemoryRequest,
    DeleteUserMemoryRequest,
    UpdateUserMemoryRequest,
    UserMemoryProfile,
)
from agent_runtime.tools.user_memory import (
    USER_MEMORY_PROPOSE_TOOL_NAME,
    UserMemoryCoordinator,
    registered_user_memory_propose,
)
from psycopg import AsyncConnection

pytestmark = pytest.mark.integration
REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_MIGRATION_SQL = (REPO_ROOT / "migrations" / "0001_core.sql").read_text(encoding="utf-8")


def _require_test_dsn() -> str:
    dsn = os.getenv("AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN")
    if not dsn:
        pytest.skip("设置 AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN 后才运行真实 PG 回归")
    try:
        target = urlsplit(dsn)
        allowed = (
            target.scheme == "postgresql"
            and target.hostname == "127.0.0.1"
            and target.port is not None
            and bool(target.username and target.password)
            and target.path == "/agent_runtime_dual_business_test"
            and not target.query
            and not target.fragment
        )
    except ValueError:
        allowed = False
    if not allowed:
        pytest.fail(
            "真实 PG 回归只允许显式指定本机专用 agent_runtime_dual_business_test 库",
            pytrace=False,
        )
    return dsn


def _principal(tenant: str, subject: str, app: str = "app-a") -> Principal:
    return Principal(
        tenant_id=tenant,
        subject_id=subject,
        application_id=app,
        roles=frozenset({"user", "release_admin", "operator", "admin"}),
        resource_scopes=frozenset({"synthetic"}),
    )


def _user_memory_manifest(agent_id: str = "assistant-mem") -> ReleaseManifest:
    spec = AgentSpec(
        agent_id=agent_id,
        release_id=f"{agent_id}-test@{uuid4().hex[:8]}",
        graph_template="bounded_tool_agent",
        graph_version="create-agent-governed@1",
        prompt_ref="assistant/system@1",
        model_profile_ref="qwen-tool-model@1",
        allowed_tools=(ToolBinding(name="user_memory_propose", version="1", max_operations_per_run=4),),
        policy_profile_ref="core-read-only@1",
        budget_profile_ref="bounded-estimate-standard@1",
        memory_profile_ref="user-memory@1",
        evaluation_profile_ref="core-regression@1",
        completion_validator_ref="core.default-completion@1",
        timeout_profile_ref="standard-interactive@1",
        stream_profile_ref="answer-no-retry-after-publish@1",
    )
    propose_entry = registered_user_memory_propose()
    return ReleaseManifest(
        spec=spec,
        source_revision="test-rev",
        source_tree_hash="a" * 64,
        dependency_lock_hash="b" * 64,
        prompt_hash="c" * 64,
        tool_schema_hashes={"user_memory_propose@1": propose_entry.spec.content_hash},
        model_profile=JsonSnapshot.capture({"model": "test"}),
        profiles=JsonSnapshot.capture(
            {
                "context_boundary": UserMemoryProfile().model_dump(mode="json"),
                "artifacts": ArtifactProfile().model_dump(mode="json"),
            }
        ),
        environment_profile_hash="d" * 64,
    )


async def _ensure_migrated(dsn: str) -> None:
    async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            exists = await (
                await conn.execute("SELECT to_regclass('runtime.schema_versions')")
            ).fetchone()
            if exists is None or exists[0] is None:
                await conn.execute(CORE_MIGRATION_SQL, prepare=False)
    await migrate_user_memory(REPO_ROOT, dsn=dsn)


def test_user_memory_crud_isolation_quota_and_concurrency() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_crud_isolation_quota_and_concurrency(dsn))


async def _run_crud_isolation_quota_and_concurrency(dsn: str) -> None:
    await _ensure_migrated(dsn)
    store = PostgresRecoveryStore(dsn, AdmissionProfile())
    memory = PostgresUserMemory(store)
    await memory.require_schema()

    health = await store.health()
    assert health["schema"] is True

    tenant = f"um-{uuid4().hex[:10]}"
    p_a = _principal(tenant, "user-a", "app-1")
    p_other_user = _principal(tenant, "user-b", "app-1")
    p_other_app = _principal(tenant, "user-a", "app-2")
    p_other_tenant = _principal(f"um-{uuid4().hex[:10]}", "user-a", "app-1")

    created = await memory.create(
        p_a,
        CreateUserMemoryRequest(
            kind="constraint",
            text="不要推荐含花生的食物",
            item_key="diet.peanut",
            idempotency_key="idem-peanut-1",
        ),
    )
    assert created.revision == 1
    assert created.state == "active"

    # 同参幂等重放
    replayed = await memory.create(
        p_a,
        CreateUserMemoryRequest(
            kind="constraint",
            text="不要推荐含花生的食物",
            item_key="diet.peanut",
            idempotency_key="idem-peanut-1",
        ),
    )
    assert replayed.memory_id == created.memory_id

    # 同键不同参返回 409
    with pytest.raises(RuntimeFault) as exc_info:
        await memory.create(
            p_a,
            CreateUserMemoryRequest(
                kind="constraint",
                text="改了内容",
                item_key="diet.peanut",
                idempotency_key="idem-peanut-1",
            ),
        )
    assert exc_info.value.code == "USER_MEMORY_IDEMPOTENCY_CONFLICT"

    # item_key 活跃冲突返回 409
    with pytest.raises(RuntimeFault) as exc_info:
        await memory.create(
            p_a,
            CreateUserMemoryRequest(
                kind="constraint",
                text="另一条花生禁忌",
                item_key="diet.peanut",
                idempotency_key="idem-peanut-2",
            ),
        )
    assert exc_info.value.code == "USER_MEMORY_KEY_CONFLICT"

    # 范围隔离
    for other in (p_other_user, p_other_app, p_other_tenant):
        assert await memory.list_active(other) == ()
        with pytest.raises(RuntimeFault) as exc_info:
            await memory.update(
                other,
                created.memory_id,
                UpdateUserMemoryRequest(expected_revision=1, text="越权修改"),
            )
        assert exc_info.value.status == 404

    # CAS 更新与冲突
    with pytest.raises(RuntimeFault) as exc_info:
        await memory.update(
            p_a, created.memory_id, UpdateUserMemoryRequest(expected_revision=99, text="新文本")
        )
    assert exc_info.value.code == "USER_MEMORY_REVISION_CONFLICT"

    updated = await memory.update(
        p_a,
        created.memory_id,
        UpdateUserMemoryRequest(expected_revision=1, text="严格避免花生制品"),
    )
    assert updated.revision == 2
    assert updated.text == "严格避免花生制品"

    # 删除即置空正文，并释放 item_key；旧幂等键重放仍返回已删除记录
    deleted = await memory.delete(p_a, created.memory_id, DeleteUserMemoryRequest(expected_revision=2))
    assert deleted.state == "deleted"
    assert deleted.text is None
    assert deleted.deleted_at is not None and deleted.purged_at is not None

    replayed_deleted = await memory.create(
        p_a,
        CreateUserMemoryRequest(
            kind="constraint",
            text="不要推荐含花生的食物",
            item_key="diet.peanut",
            idempotency_key="idem-peanut-1",
        ),
    )
    assert replayed_deleted.memory_id == created.memory_id
    assert replayed_deleted.state == "deleted"

    # 并发创建第 33 条 constraint 仅 1 个成功
    p_quota = _principal(tenant, "user-quota", "app-1")
    for idx in range(31):
        await memory.create(
            p_quota,
            CreateUserMemoryRequest(
                kind="constraint",
                text=f"规则{idx}",
                idempotency_key=f"q-{idx}",
            ),
        )
    results = await asyncio.gather(
        memory.create(
            p_quota,
            CreateUserMemoryRequest(kind="constraint", text="并发A", idempotency_key="q-race-a"),
        ),
        memory.create(
            p_quota,
            CreateUserMemoryRequest(kind="constraint", text="并发B", idempotency_key="q-race-b"),
        ),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, BaseException)]
    faults = [r for r in results if isinstance(r, RuntimeFault)]
    assert len(successes) == 1
    assert len(faults) == 1 and faults[0].code == "USER_MEMORY_LIMIT_EXCEEDED"

    # 总字符数上限 2500 校验
    p_chars = _principal(tenant, "user-chars", "app-1")
    for idx in range(12):
        await memory.create(
            p_chars,
            CreateUserMemoryRequest(
                kind="preference",
                text="字" * 200,
                idempotency_key=f"chars-{idx}",
            ),
        )
    with pytest.raises(RuntimeFault) as exc_info:
        await memory.create(
            p_chars,
            CreateUserMemoryRequest(
                kind="preference",
                text="字" * 101,
                idempotency_key="chars-over",
            ),
        )
    assert exc_info.value.code == "USER_MEMORY_LIMIT_EXCEEDED"


def test_user_memory_proposal_snapshot_and_retention_redaction() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_proposal_snapshot_and_retention_redaction(dsn))


async def _run_proposal_snapshot_and_retention_redaction(dsn: str) -> None:
    await _ensure_migrated(dsn)
    store = PostgresRecoveryStore(dsn, AdmissionProfile())
    memory = PostgresUserMemory(store)
    retention = PostgresRetention(store)

    tenant = f"um-flow-{uuid4().hex[:10]}"
    actor = _principal(tenant, "user-flow", "app-1")
    manifest = _user_memory_manifest(f"agent-{uuid4().hex[:8]}")
    await store.register_release(actor, manifest)
    async with store._transaction() as conn:
        await conn.execute(
            """INSERT INTO runtime.active_releases (tenant_id, application_id, agent_id, release_id)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (tenant_id, application_id, agent_id)
               DO UPDATE SET release_id = EXCLUDED.release_id""",
            (
                actor.tenant_id,
                actor.application_id,
                manifest.spec.agent_id,
                manifest.spec.release_id,
            ),
        )
        await conn.execute("DELETE FROM runtime.worker_registration")

    worker_id = f"worker-{uuid4().hex[:8]}"
    await store.register_worker(worker_id)
    try:
        session_id = await store.create_session(actor, SessionRequest(agent_id=manifest.spec.agent_id))
        run_view = await store.create_run(
            actor,
            session_id,
            RunRequest(request_id=f"req-{uuid4().hex[:8]}", message="记住我不吃香菜", expected_revision=0),
        )
        claimed = await store.claim(worker_id)
        assert claimed is not None and claimed.run_id == run_view.run_id

        # 先写一条初始档案并冻结快照
        base_item = await memory.create(
            actor,
            CreateUserMemoryRequest(kind="constraint", text="不要放香菜", idempotency_key="init-1"),
        )
        snap1 = await memory.capture_snapshot(claimed, worker_id)
        assert len(snap1.constraints) == 1 and snap1.constraints[0].memory_id == base_item.memory_id

        # 中途修改档案不影响原 run 快照
        await memory.update(
            actor, base_item.memory_id, UpdateUserMemoryRequest(expected_revision=1, text="改为少放葱")
        )
        snap2 = await memory.capture_snapshot(claimed, worker_id)
        assert snap2.content_hash == snap1.content_hash
        assert snap2.constraints[0].text == "不要放香菜"

        # 模型提议 + SSE 事件 + 幂等 + 参数冲突
        op_id = "mem-" + canonical_hash({"run": claimed.run_id, "logical": "call-1"})
        prop = await memory.stage_proposal(
            claimed, worker_id, op_id, "call-1", "preference", "回答请分点列出", "style.bullets"
        )
        prop_again = await memory.stage_proposal(
            claimed, worker_id, op_id, "call-1", "preference", "回答请分点列出", "style.bullets"
        )
        assert prop_again.proposal_id == prop.proposal_id

        with pytest.raises(RuntimeFault) as exc_info:
            await memory.stage_proposal(
                claimed, worker_id, op_id, "call-1", "preference", "被篡改的正文", "style.bullets"
            )
        assert exc_info.value.code == "LOGICAL_CALL_CONFLICT"

        listed = await memory.list_proposals(actor, state="pending", run_id=claimed.run_id)
        assert [p.proposal_id for p in listed] == [prop.proposal_id]

        # 确认提议 + 幂等重放 + 非法重复确认拒绝
        confirmed_prop, confirmed_item = await memory.confirm(
            actor, prop.proposal_id, ConfirmMemoryProposalRequest(idempotency_key="confirm-1")
        )
        assert confirmed_prop.state == "confirmed"
        assert confirmed_item.source_kind == "confirmed_proposal"
        assert confirmed_item.source_ref["proposal_id"] == prop.proposal_id

        confirmed_again, item_again = await memory.confirm(
            actor, prop.proposal_id, ConfirmMemoryProposalRequest(idempotency_key="confirm-1")
        )
        assert confirmed_again.proposal_id == prop.proposal_id
        assert item_again.memory_id == confirmed_item.memory_id

        with pytest.raises(RuntimeFault) as exc_info:
            await memory.confirm(
                actor, prop.proposal_id, ConfirmMemoryProposalRequest(idempotency_key="confirm-2")
            )
        assert exc_info.value.code == "USER_MEMORY_PROPOSAL_CLOSED"

        # 第二条提议测试拒绝置空正文
        op_id_2 = "mem-" + canonical_hash({"run": claimed.run_id, "logical": "call-2"})
        prop2 = await memory.stage_proposal(
            claimed, worker_id, op_id_2, "call-2", "preference", "使用英文回答"
        )
        rejected = await memory.reject(actor, prop2.proposal_id)
        assert rejected.state == "rejected" and rejected.text is None and rejected.purged_at is not None

        # 非授权直接篡改或删除快照必须被触发器拦截
        async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
            with pytest.raises(psycopg.Error):
                await conn.execute(
                    "UPDATE runtime_user_memory.run_user_memory_snapshots SET payload = NULL WHERE run_id = %s",
                    (claimed.run_id,),
                )
            await conn.rollback()
            with pytest.raises(psycopg.Error):
                await conn.execute(
                    "DELETE FROM runtime_user_memory.run_user_memory_snapshots WHERE run_id = %s",
                    (claimed.run_id,),
                )
            await conn.rollback()

        # 结束 run 后执行会话清理，验证授权清理可脱敏清空 snapshots.payload 与 proposals.text
        await store.fail(worker_id, claimed.run_id, "TEST_CLEANUP")
        job = await retention.request(
            actor,
            session_id,
            CleanupRequest(
                request_id=f"clean-{uuid4().hex[:8]}",
                kind="session",
                reason="delete",
                expected_revision=0,
            ),
        )
        async with store._transaction() as conn:
            await conn.execute(
                "UPDATE runtime.cleanup_jobs SET state='running', phase='payloads' WHERE job_id=%s",
                (job.job_id,),
            )
            job_row = await store._one(
                conn, "SELECT * FROM runtime.cleanup_jobs WHERE job_id=%s", (job.job_id,)
            )
            sess_row = await store._one(
                conn, "SELECT * FROM runtime.sessions WHERE session_id=%s", (session_id,)
            )
            run_rows = await (
                await conn.execute("SELECT * FROM runtime.runs WHERE session_id=%s", (session_id,))
            ).fetchall()
            await retention._purge(conn, sess_row, run_rows, job_row)

        async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
            snap_row = await (
                await conn.execute(
                    "SELECT payload, purged_at FROM runtime_user_memory.run_user_memory_snapshots WHERE run_id = %s",
                    (claimed.run_id,),
                )
            ).fetchone()
            assert snap_row is not None and snap_row[0] is None and snap_row[1] is not None
            prop_rows = await (
                await conn.execute(
                    "SELECT text, purged_at FROM runtime_user_memory.user_memory_proposals WHERE session_id = %s",
                    (session_id,),
                )
            ).fetchall()
            assert prop_rows and all(r[0] is None and r[1] is not None for r in prop_rows)
    finally:
        async with store._transaction() as conn:
            await conn.execute(
                "DELETE FROM runtime.worker_registration WHERE identity = %s",
                (worker_id,),
            )


def test_user_memory_coordinator_dispatch_and_evaluation_forbidden() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_coordinator_dispatch_and_evaluation_forbidden(dsn))


async def _run_coordinator_dispatch_and_evaluation_forbidden(dsn: str) -> None:
    await _ensure_migrated(dsn)
    store = PostgresRecoveryStore(dsn, AdmissionProfile())
    memory = PostgresUserMemory(store)
    coordinator = UserMemoryCoordinator(memory, (registered_user_memory_propose(),))

    tenant = f"um-coord-{uuid4().hex[:10]}"
    actor = _principal(tenant, "user-coord", "app-1")
    manifest = _user_memory_manifest(f"agent-coord-{uuid4().hex[:8]}")
    await store.register_release(actor, manifest)
    async with store._transaction() as conn:
        await conn.execute(
            """INSERT INTO runtime.active_releases (tenant_id, application_id, agent_id, release_id)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (tenant_id, application_id, agent_id)
               DO UPDATE SET release_id = EXCLUDED.release_id""",
            (
                actor.tenant_id,
                actor.application_id,
                manifest.spec.agent_id,
                manifest.spec.release_id,
            ),
        )
        await conn.execute("DELETE FROM runtime.worker_registration")

    worker_id = f"worker-{uuid4().hex[:8]}"
    await store.register_worker(worker_id)
    try:
        session_id = await store.create_session(actor, SessionRequest(agent_id=manifest.spec.agent_id))
        run_view = await store.create_run(
            actor,
            session_id,
            RunRequest(
                request_id=f"req-{uuid4().hex[:8]}",
                message="以后请用简洁中文回答",
                expected_revision=0,
            ),
        )
        claimed = await store.claim(worker_id)
        assert claimed is not None and claimed.run_id == run_view.run_id

        receipt = await coordinator.execute(
            claimed,
            worker_id,
            USER_MEMORY_PROPOSE_TOOL_NAME,
            "logical-coord-1",
            {"kind": "preference", "text": "使用简洁中文回答", "item_key": "style.concise"},
        )
        assert receipt.operation_id.startswith("mem-")
        assert isinstance(receipt.data, dict)
        proposal_id = receipt.data["proposal_id"]
        assert receipt.data["state"] == "pending"

        # 核对 tool_dispatches 递增、公开 SSE 事件不含正文
        async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
            run_row = await (
                await conn.execute(
                    "SELECT tool_dispatches FROM runtime.runs WHERE run_id = %s",
                    (claimed.run_id,),
                )
            ).fetchone()
            assert run_row is not None and int(run_row[0]) == 1
            event_row = await (
                await conn.execute(
                    """SELECT type, payload FROM runtime.events
                       WHERE run_id = %s AND type = 'user_memory.proposed'""",
                    (claimed.run_id,),
                )
            ).fetchone()
            assert event_row is not None
            payload = event_row[1]
            assert payload["proposal_id"] == proposal_id
            assert payload["kind"] == "preference"
            assert payload["item_key"] == "style.concise"
            assert "text" not in payload

        # 评测上下文禁止访问生产档案（capture_snapshot 与 stage_proposal 均返回 422），
        # 同时普通用户的档案维护接口不受评测会话影响
        await store.fail(worker_id, claimed.run_id, "DONE_COORD_TEST")
        async with store._transaction() as conn:
            await conn.execute(
                """UPDATE runtime.worker_registration
                   SET active_run_id = NULL, state = 'idle'
                   WHERE identity = %s""",
                (worker_id,),
            )
        eval_actor = Principal(
            tenant_id=actor.tenant_id,
            subject_id=actor.subject_id,
            application_id=actor.application_id,
            roles=frozenset({"user", "evaluator", "evaluation_admin"}),
            resource_scopes=frozenset({"synthetic"}),
        )
        eval_ctx = await store.create_evaluation(
            eval_actor,
            EvaluationRequest(
                candidate_release_id=manifest.spec.release_id,
                dataset_hash="e" * 64,
                gate_policy_version="gate-v1",
                resource_scopes=frozenset({"synthetic"}),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            ),
        )
        eval_session_id = await store.create_session(
            eval_actor,
            SessionRequest(
                agent_id=manifest.spec.agent_id,
                evaluation_context_id=eval_ctx.context_id,
            ),
        )
        eval_run_view = await store.create_run(
            eval_actor,
            eval_session_id,
            RunRequest(
                request_id=f"req-eval-{uuid4().hex[:8]}",
                message="评测场景测试",
                expected_revision=0,
            ),
        )
        eval_claimed = await store.claim(worker_id)
        assert eval_claimed is not None and eval_claimed.run_id == eval_run_view.run_id

        with pytest.raises(RuntimeFault) as exc_snap:
            await memory.capture_snapshot(eval_claimed, worker_id)
        assert exc_snap.value.code == "USER_MEMORY_EVALUATION_FORBIDDEN"
        assert exc_snap.value.status == 422

        with pytest.raises(RuntimeFault) as exc_prop:
            await coordinator.execute(
                eval_claimed,
                worker_id,
                USER_MEMORY_PROPOSE_TOOL_NAME,
                "logical-coord-eval",
                {"kind": "constraint", "text": "评测上下文不应写入"},
            )
        assert exc_prop.value.code == "USER_MEMORY_EVALUATION_FORBIDDEN"
        assert exc_prop.value.status == 422

        # 普通用户仍可正常维护自己的档案
        normal_item = await memory.create(
            actor,
            CreateUserMemoryRequest(
                kind="constraint",
                text="评测期间普通用户可正常写入",
                idempotency_key=f"idem-normal-{uuid4().hex[:8]}",
            ),
        )
        assert normal_item.state == "active"
    finally:
        async with store._transaction() as conn:
            await conn.execute(
                "DELETE FROM runtime.worker_registration WHERE identity = %s",
                (worker_id,),
            )


def _execution_profile() -> ExecutionProfile:
    return ExecutionProfile(
        route=ResolvedModelRoute(
            provider="stub",
            model="qwen-tool-model@1",
            adapter_ref="stub.chat@1",
            configuration_hash="e" * 64,
            max_output_tokens=200,
            context_window_tokens=32768,
            capabilities=("tool_calling",),
            capabilities_verified=True,
        ),
        budget=BudgetProfile(
            version="test-budget@1",
            max_input_tokens=4000,
            max_output_tokens=200,
            max_total_tokens=8000,
            execution_budget_ms=120000,
        ),
    )


async def _activate(store: PostgresRecoveryStore, actor: Principal, manifest: ReleaseManifest) -> None:
    await store.register_release(actor, manifest)
    async with store._transaction() as conn:
        await conn.execute(
            """INSERT INTO runtime.active_releases (tenant_id, application_id, agent_id, release_id)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (tenant_id, application_id, agent_id)
               DO UPDATE SET release_id = EXCLUDED.release_id""",
            (
                actor.tenant_id,
                actor.application_id,
                manifest.spec.agent_id,
                manifest.spec.release_id,
            ),
        )


def test_user_memory_projection_quota_isolation_expiry_and_cursor() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_projection_quota_isolation_expiry_and_cursor(dsn))


async def _run_projection_quota_isolation_expiry_and_cursor(dsn: str) -> None:
    await _ensure_migrated(dsn)
    store = PostgresRecoveryStore(dsn, AdmissionProfile())
    memory = PostgresUserMemory(store)
    artifacts = PostgresArtifacts(store, ArtifactProfile())
    tenant = f"um-fix-{uuid4().hex[:10]}"
    actor = _principal(tenant, "user-fix", "app-1")
    other = _principal(tenant, "user-other", "app-1")
    manifest = _user_memory_manifest(f"agent-fix-{uuid4().hex[:8]}")
    await _activate(store, actor, manifest)
    async with store._transaction() as conn:
        await conn.execute("DELETE FROM runtime.worker_registration")
    worker_id = f"worker-{uuid4().hex[:8]}"
    await store.register_worker(worker_id)
    try:
        session_id = await store.create_session(
            actor, SessionRequest(agent_id=manifest.spec.agent_id)
        )
        created = await store.create_run(
            actor,
            session_id,
            RunRequest(
                request_id=f"req-{uuid4().hex[:8]}",
                message="记住我的格式要求",
                expected_revision=0,
            ),
        )
        claimed = await store.claim(worker_id)
        assert claimed is not None and claimed.run_id == created.run_id
        coordinator = UserMemoryCoordinator(memory, (registered_user_memory_propose(),))
        receipt = await coordinator.execute(
            claimed,
            worker_id,
            USER_MEMORY_PROPOSE_TOOL_NAME,
            "logical-project-1",
            {"kind": "preference", "text": "回答使用短句", "item_key": "style.short"},
        )
        assert isinstance(receipt.data, dict)
        projected = await artifacts.project(claimed, worker_id, receipt)
        assert projected.as_object()["proposal_id"] == receipt.data["proposal_id"]
        replayed = await artifacts.project_messages(
            claimed,
            worker_id,
            JsonSnapshot.capture(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-1",
                                "type": "function",
                                "function": {
                                    "name": USER_MEMORY_PROPOSE_TOOL_NAME,
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "tc-1",
                        "content": canonical_json(
                            {
                                "operation_id": receipt.operation_id,
                                "data": receipt.data,
                                "status": "succeeded",
                            }
                        ),
                    },
                ]
            ),
        )
        assert receipt.operation_id in replayed.canonical_text
        assert await memory.list_proposals(other, run_id=claimed.run_id) == ()
        with pytest.raises(RuntimeFault) as hidden:
            await memory.confirm(
                other,
                str(receipt.data["proposal_id"]),
                ConfirmMemoryProposalRequest(idempotency_key="other-confirm"),
            )
        assert hidden.value.status == 404
        _, confirmed_item = await memory.confirm(
            actor,
            str(receipt.data["proposal_id"]),
            ConfirmMemoryProposalRequest(idempotency_key="confirm-project"),
        )
        await store.fail(worker_id, claimed.run_id, "DONE_FIRST")
        async with store._transaction() as conn:
            await conn.execute(
                """UPDATE runtime.worker_registration
                   SET active_run_id = NULL, state = 'idle' WHERE identity = %s""",
                (worker_id,),
            )
        next_view = await store.create_run(
            actor,
            session_id,
            RunRequest(
                request_id=f"req-{uuid4().hex[:8]}",
                message="下一轮应看到已确认偏好",
                expected_revision=0,
            ),
        )
        next_run = await store.claim(worker_id)
        assert next_run is not None and next_run.run_id == next_view.run_id
        snap = await memory.capture_snapshot(next_run, worker_id)
        assert any(item.text == "回答使用短句" for item in snap.preferences)
        assert confirmed_item.memory_id in {item.memory_id for item in snap.preferences}

        filler = _principal(tenant, "user-quota-fix", "app-1")
        for index in range(12):
            await memory.create(
                filler,
                CreateUserMemoryRequest(
                    kind="preference", text="甲" * 200, idempotency_key=f"seed-{index}"
                ),
            )
        short = await memory.create(
            filler,
            CreateUserMemoryRequest(
                kind="preference", text="乙" * 96, idempotency_key="seed-short"
            ),
        )
        with pytest.raises(RuntimeFault) as over_update:
            await memory.update(
                filler,
                short.memory_id,
                UpdateUserMemoryRequest(expected_revision=1, text="乙" * 200),
            )
        assert over_update.value.code == "USER_MEMORY_LIMIT_EXCEEDED"

        expired = await memory.stage_proposal(
            next_run,
            worker_id,
            "mem-" + canonical_hash({"run": next_run.run_id, "logical": "expire"}),
            "expire-call",
            "constraint",
            "这条提议会过期",
        )
        async with store._transaction() as conn:
            await conn.execute(
                """UPDATE runtime_user_memory.user_memory_proposals
                   SET expires_at = clock_timestamp() - interval '1 second'
                   WHERE proposal_id = %s""",
                (expired.proposal_id,),
            )
        with pytest.raises(RuntimeFault) as closed:
            await memory.confirm(
                actor,
                expired.proposal_id,
                ConfirmMemoryProposalRequest(idempotency_key="confirm-expired"),
            )
        assert closed.value.code == "USER_MEMORY_PROPOSAL_CLOSED"
        listed = await memory.list_proposals(actor, run_id=next_run.run_id)
        expired_row = next(item for item in listed if item.proposal_id == expired.proposal_id)
        assert expired_row.state == "expired" and expired_row.text is None
        async with store._transaction() as conn:
            cursor_after = await (
                await conn.execute(
                    "SELECT summary_cursor_hash FROM runtime.sessions WHERE session_id = %s",
                    (session_id,),
                )
            ).fetchone()
            summaries = await (
                await conn.execute(
                    "SELECT count(*) AS count FROM runtime.session_summaries WHERE session_id = %s",
                    (session_id,),
                )
            ).fetchone()
        assert cursor_after is not None and cursor_after["summary_cursor_hash"] is None
        assert summaries is not None and int(summaries["count"]) == 0
    finally:
        async with store._transaction() as conn:
            await conn.execute(
                "DELETE FROM runtime.worker_registration WHERE identity = %s",
                (worker_id,),
            )


def test_session_only_runs_without_user_memory_schema() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_session_only_without_schema(dsn))


async def _summarize_unused(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("session-only 构建不应调用摘要模型")


async def _run_session_only_without_schema(dsn: str) -> None:
    await _ensure_migrated(dsn)
    async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=5) as conn:
        await conn.execute("DROP SCHEMA IF EXISTS runtime_user_memory CASCADE")
        await conn.commit()
    worker_id = f"worker-{uuid4().hex[:8]}"
    try:
        store = PostgresRecoveryStore(dsn, AdmissionProfile())
        assert (await store.health())["schema"] is True
        actor = _principal(f"um-off-{uuid4().hex[:8]}", "user-off", "app-1")
        prompt = "请生成有来源摘要"
        profile = ContextProfile(summary_prompt_hash=hashlib.sha256(prompt.encode()).hexdigest())
        spec = AgentSpec(
            agent_id=f"agent-off-{uuid4().hex[:8]}",
            release_id=f"off-test@{uuid4().hex[:8]}",
            graph_template="bounded_tool_agent",
            graph_version="create-agent-governed@1",
            prompt_ref="assistant/system@1",
            model_profile_ref="qwen-tool-model@1",
            policy_profile_ref="core-read-only@1",
            budget_profile_ref="bounded-estimate-standard@1",
            memory_profile_ref="session-only@1",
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
                    "context": profile.model_dump(mode="json"),
                    "context_boundary": MemoryBoundaryProfile().model_dump(mode="json"),
                    "artifacts": ArtifactProfile().model_dump(mode="json"),
                }
            ),
            environment_profile_hash="d" * 64,
        )
        await _activate(store, actor, manifest)
        async with store._transaction() as conn:
            await conn.execute("DELETE FROM runtime.worker_registration")
        await store.register_worker(worker_id)
        session_id = await store.create_session(actor, SessionRequest(agent_id=spec.agent_id))
        await store.create_run(
            actor,
            session_id,
            RunRequest(
                request_id=f"req-{uuid4().hex[:8]}", message="普通会话", expected_revision=0
            ),
        )
        claimed = await store.claim(worker_id)
        assert claimed is not None
        pipeline = ContextPipeline(
            PostgresContextSource(store),
            PostgresArtifacts(store, ArtifactProfile()),
            _summarize_unused,  # type: ignore[arg-type]
            _execution_profile(),
            profile,
            prompt,
            user_memory=None,
        )
        built = await pipeline.build(
            claimed,
            worker_id,
            JsonSnapshot.capture(
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": claimed.request.message},
                ]
            ),
            JsonSnapshot.capture([]),
        )
        assert "user_memory" not in built.messages.canonical_text
    finally:
        async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=5) as conn:
            await conn.execute(
                "DELETE FROM runtime.worker_registration WHERE identity = %s", (worker_id,)
            )
            await conn.commit()
        await migrate_user_memory(REPO_ROOT, dsn=dsn)


def test_proposal_fingerprint_survives_redaction_and_locked_expiry_hides_text() -> None:
    dsn = _require_test_dsn()
    run_pg(_run_proposal_fingerprint_and_locked_expiry(dsn))


async def _run_proposal_fingerprint_and_locked_expiry(dsn: str) -> None:
    await _ensure_migrated(dsn)
    store = PostgresRecoveryStore(dsn, AdmissionProfile())
    memory = PostgresUserMemory(store)
    tenant = f"um-fp-{uuid4().hex[:10]}"
    actor = _principal(tenant, "user-fp", "app-1")
    manifest = _user_memory_manifest(f"agent-fp-{uuid4().hex[:8]}")
    await _activate(store, actor, manifest)
    async with store._transaction() as conn:
        await conn.execute("DELETE FROM runtime.worker_registration")
    worker_id = f"worker-{uuid4().hex[:8]}"
    await store.register_worker(worker_id)
    try:
        session_id = await store.create_session(
            actor, SessionRequest(agent_id=manifest.spec.agent_id)
        )
        created = await store.create_run(
            actor,
            session_id,
            RunRequest(
                request_id=f"req-{uuid4().hex[:8]}",
                message="记住称呼",
                expected_revision=0,
            ),
        )
        claimed = await store.claim(worker_id)
        assert claimed is not None and claimed.run_id == created.run_id
        logical = "logical-fingerprint"
        operation_id = "mem-" + canonical_hash({"run": claimed.run_id, "logical": logical})
        original = await memory.stage_proposal(
            claimed, worker_id, operation_id, logical, "preference", "请称呼我为小林", "name.preferred"
        )
        rejected = await memory.reject(actor, original.proposal_id)
        assert rejected.text is None
        replayed = await memory.stage_proposal(
            claimed, worker_id, operation_id, logical, "preference", "请称呼我为小林", "name.preferred"
        )
        assert replayed.proposal_id == original.proposal_id
        with pytest.raises(RuntimeFault) as conflict:
            await memory.stage_proposal(
                claimed, worker_id, operation_id, logical, "preference", "请改成别的称呼", "name.preferred"
            )
        assert conflict.value.code == "LOGICAL_CALL_CONFLICT"

        held = await memory.stage_proposal(
            claimed,
            worker_id,
            "mem-" + canonical_hash({"run": claimed.run_id, "logical": "held"}),
            "held-call",
            "constraint",
            "锁住时不能看到这条正文",
        )
        async with store._transaction() as conn:
            await conn.execute(
                """UPDATE runtime_user_memory.user_memory_proposals
                   SET expires_at = clock_timestamp() - interval '1 second'
                   WHERE proposal_id = %s""",
                (held.proposal_id,),
            )
        async with await AsyncConnection.connect(dsn, connect_timeout=5) as locker:
            await locker.execute(
                """SELECT proposal_id FROM runtime_user_memory.user_memory_proposals
                   WHERE proposal_id = %s FOR UPDATE""",
                (held.proposal_id,),
            )
            pending = await memory.list_proposals(actor, state="pending", run_id=claimed.run_id)
            assert all(item.proposal_id != held.proposal_id for item in pending)
            visible = await memory.list_proposals(actor, run_id=claimed.run_id)
            masked = next(item for item in visible if item.proposal_id == held.proposal_id)
            assert masked.state == "expired" and masked.text is None
            await locker.rollback()
    finally:
        async with store._transaction() as conn:
            await conn.execute(
                "DELETE FROM runtime.worker_registration WHERE identity = %s",
                (worker_id,),
            )


