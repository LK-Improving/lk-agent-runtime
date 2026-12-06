"""Step 3 双业务端到端测试：同进程托管 assistant + ticket_demo，验证工具隔离、审批与 SSE 回放。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from agent_runtime.bootstrap.api import create_app
from agent_runtime.contracts.context import ContextProfile
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.execution import ExecutionLedger, ReadReservation
from agent_runtime.contracts.hashing import RunRequest, canonical_hash
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import (
    AnswerCandidate,
    ClaimedRun,
    Principal,
    RunEngine,
    RuntimeFault,
    RuntimeStore,
    RunView,
    SessionRequest,
)
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec
from agent_runtime.contracts.state import ReceiptState, TaskState, ToolReceipt, ValidationReport
from agent_runtime.contracts.writes import (
    ApprovalDecisionRequest,
    DispatchPermit,
    ExecutionSuspended,
    ExternalWriteResult,
    SuspensionProof,
    WriteLedger,
    WriteOperation,
    WriteProposal,
)
from agent_runtime.runtime.extensions import ExtensionChain
from agent_runtime.runtime.plugins import load_plugins, plugins_for_agent
from agent_runtime.runtime.registry import AgentBundle, AgentRegistry
from agent_runtime.runtime.worker import Worker
from agent_runtime.tools.reads import ReadCoordinator
from agent_runtime.tools.writes import WriteCoordinator, WriteRegistry

from domains.ticket_demo.plugin import build_ticket_plugin
from domains.ticket_demo.tools import TicketStore

_ACTOR = Principal(
    tenant_id="tenant-demo",
    subject_id="user-demo",
    application_id="app-demo",
    roles=frozenset({"user", "approver"}),
)


def _manifest_from_config(root: Path, config_path: str, tools: list[Any]) -> ReleaseManifest:
    spec = AgentSpec.model_validate_json((root / config_path).read_bytes())
    allowed_map = {item.spec.as_object()["name"]: item.spec.content_hash for item in tools}
    filtered = tuple(item for item in spec.allowed_tools if item.name in allowed_map)
    spec = spec.model_copy(update={"allowed_tools": filtered})
    digest = canonical_hash({"config": config_path})
    return ReleaseManifest(
        spec=spec,
        source_revision=None,
        source_tree_hash=digest,
        dependency_lock_hash=digest,
        prompt_hash=digest,
        tool_schema_hashes={
            f"{item.name}@{item.version}": allowed_map[item.name] for item in spec.allowed_tools
        },
        model_profile={"provider": "stub", "model": "dual-e2e"},
        profiles={"environment": {"env": "test"}},
        environment_profile_hash=digest,
    )


class _InMemoryPlatformStore:
    """内存版统一存储，完整串联 API、审批、Read/WriteLedger 与 Worker 状态流转。"""

    def __init__(self, manifests: dict[str, ReleaseManifest]) -> None:
        self.manifests = manifests
        self.sessions: dict[str, str] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self.run_events: dict[str, list[dict[str, Any]]] = {}
        self.queue: list[str] = []
        self.read_receipts_by_key: dict[tuple[str, str], ToolReceipt] = {}
        self.read_args_hash: dict[str, str] = {}
        self.operations: dict[str, WriteOperation] = {}
        self.approvals: dict[str, dict[str, Any]] = {}
        self.released_sse_leases: list[str] = []
        self._worker: Worker | None = None
        self._seq = 0

    def bind_worker(self, worker: Worker) -> None:
        self._worker = worker

    def _emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        bucket = self.run_events.setdefault(run_id, [])
        bucket.append({"seq": len(bucket) + 1, "type": event_type, "payload": payload})

    async def health(self) -> dict[str, Any]:
        return {
            "database": True,
            "schema": True,
            "worker_registered": True,
            "worker_fresh": True,
            "checkpoint": True,
        }

    async def admit_read(self, actor: Principal) -> None:
        return None

    async def create_session(self, actor: Principal, request: SessionRequest) -> str:
        if request.agent_id not in self.manifests:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 404)
        self._seq += 1
        sid = f"sess-{request.agent_id}-{self._seq}"
        self.sessions[sid] = request.agent_id
        return sid

    async def create_run(self, actor: Principal, session_id: str, request: RunRequest) -> RunView:
        agent_id = self.sessions[session_id]
        manifest = self.manifests[agent_id]
        self._seq += 1
        run_id = f"run-{agent_id}-{self._seq}"
        now = datetime.now(UTC)
        self.runs[run_id] = {
            "run_id": run_id,
            "session_id": session_id,
            "agent_id": agent_id,
            "principal": actor,
            "request": request,
            "manifest": manifest,
            "status": "queued",
            "revision": 0,
            "result": None,
            "error_code": None,
            "created_at": now,
            "suspension": None,
        }
        self.queue.append(run_id)
        self._emit(run_id, "run.accepted", {"agent_id": agent_id, "release_id": manifest.spec.release_id})
        return self._view(run_id)

    def _view(self, run_id: str) -> RunView:
        row = self.runs[run_id]
        manifest: ReleaseManifest = row["manifest"]
        return RunView(
            run_id=run_id,
            session_id=row["session_id"],
            status=row["status"],
            revision=row["revision"],
            release_id=manifest.spec.release_id,
            manifest_hash=manifest.content_hash(),
            environment_profile_hash=manifest.environment_profile_hash,
            cancel_requested=False,
            recovery_required=False,
            result=row["result"],
            error_code=row["error_code"],
            created_at=row["created_at"],
        )

    async def get_run(self, actor: Principal, run_id: str) -> RunView:
        return self._view(run_id)

    async def events(self, actor: Principal, run_id: str, after_seq: int) -> list[dict[str, Any]]:
        return [ev for ev in self.run_events.get(run_id, []) if int(ev["seq"]) > after_seq]

    async def acquire_sse(self, actor: Principal) -> str:
        self._seq += 1
        return f"sse-{self._seq}"

    async def renew_sse(self, actor: Principal, lease_id: str) -> None:
        return None

    async def release_sse(self, lease_id: str) -> None:
        self.released_sse_leases.append(lease_id)

    async def register_worker(self, identity: str) -> None:
        return None

    async def heartbeat(self, identity: str) -> None:
        return None

    async def worker_unready(self, identity: str) -> None:
        return None

    async def continue_run(self, identity: str, run_id: str) -> bool:
        return True

    async def claim(self, identity: str) -> ClaimedRun | None:
        if not self.queue:
            if self._worker is not None:
                self._worker.stop_claiming()
            return None
        run_id = self.queue.pop(0)
        row = self.runs[run_id]
        row["status"] = "running"
        row["revision"] += 1
        return ClaimedRun(
            run_id=run_id,
            session_id=row["session_id"],
            principal=row["principal"],
            request=row["request"],
            manifest=row["manifest"],
            execution_deadline=datetime.now(UTC) + timedelta(minutes=5),
            history=JsonSnapshot.capture([]),
            suspension=row["suspension"],
        )

    async def record_execution_version(
        self,
        identity: str,
        run: ClaimedRun,
        phase: str,
        observation: ExecutionVersion | None,
        error_code: str | None = None,
    ) -> int:
        return 1

    async def started(
        self,
        identity: str,
        run: ClaimedRun,
        observed_manifest_hash: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        self._emit(run.run_id, "run.started", {"observed_manifest_hash": observed_manifest_hash})

    async def complete(
        self,
        identity: str,
        run: ClaimedRun,
        candidate: AnswerCandidate,
        *,
        version_ref: int | None = None,
    ) -> None:
        row = self.runs[run.run_id]
        row["status"] = "succeeded"
        row["revision"] += 1
        row["result"] = {"answer": candidate.answer, "task_outcome": candidate.task_outcome}
        self._emit(run.run_id, "run.completed", {"status": "succeeded", "answer": candidate.answer})

    async def fail(
        self,
        identity: str,
        run_id: str,
        code: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        row = self.runs[run_id]
        row["status"] = "failed"
        row["error_code"] = code
        self._emit(run_id, "run.failed", {"error_code": code})

    async def finish_slot(self, identity: str) -> None:
        return None

    async def release_worker(self, identity: str) -> None:
        return None

    # ---- ExecutionLedger（只读工具） ----
    async def reserve_read(
        self,
        run: ClaimedRun,
        owner: str,
        logical_id: str,
        spec: JsonSnapshot,
        arguments: JsonSnapshot,
    ) -> ReadReservation:
        key = (run.run_id, logical_id)
        existing = self.read_receipts_by_key.get(key)
        self._seq += 1
        op_id = existing.operation_id if existing else f"rop-{self._seq}"
        att_id = existing.attempt_id if existing else f"ratt-{self._seq}"
        self.read_args_hash[op_id] = arguments.content_hash
        return ReadReservation(operation_id=op_id, attempt_id=att_id, receipt=existing)

    async def save_read(
        self, reservation: ReadReservation, data: JsonSnapshot | None, error: str | None
    ) -> ToolReceipt:
        receipt = ToolReceipt(
            operation_id=reservation.operation_id,
            attempt_id=reservation.attempt_id,
            status=ReceiptState.FAILED if error else ReceiptState.SUCCEEDED,
            args_hash=self.read_args_hash[reservation.operation_id],
            data=data.as_object() if data is not None else None,
            error_code=error,
            cost_status="not_billable",
        )
        return receipt

    # ---- WriteLedger（受控写工具与审批） ----
    async def prepare_write(
        self, actor: Principal, owner: str, proposal: WriteProposal
    ) -> WriteOperation:
        for existing in self.operations.values():
            if existing.run_id == proposal.run_id and existing.logical_call_id == proposal.logical_call_id:
                return existing
        self._seq += 1
        op_id = f"wop-{self._seq}"
        approval_id = f"appr-{self._seq}"
        binding_hash = canonical_hash(
            {
                "operation_id": op_id,
                "tool_hash": proposal.tool.content_hash,
                "args_hash": proposal.arguments.content_hash,
                "action_key": proposal.action_key,
            }
        )
        op = WriteOperation(
            operation_id=op_id,
            run_id=proposal.run_id,
            logical_call_id=proposal.logical_call_id,
            principal=actor,
            tool=proposal.tool,
            arguments=proposal.arguments,
            action_key=proposal.action_key,
            plan_hash=proposal.plan_hash,
            binding_hash=binding_hash,
            approval_id=approval_id,
            state="prepared",
        )
        self.operations[op_id] = op
        self.approvals[approval_id] = {
            "approval_id": approval_id,
            "operation_id": op_id,
            "run_id": proposal.run_id,
            "binding_hash": binding_hash,
            "status": "pending",
            "revision": 0,
        }
        self._emit(proposal.run_id, "approval.requested", {"approval_id": approval_id, "operation_id": op_id})
        return op

    async def park_write(self, owner: str, proof: SuspensionProof) -> None:
        row = self.runs[proof.run_id]
        row["status"] = "waiting_approval"
        row["suspension"] = JsonSnapshot.capture({"operation_id": proof.operation_id})
        self._emit(proof.run_id, "run.waiting_approval", {"operation_id": proof.operation_id})

    async def list_approvals(
        self, actor: Principal, after: str, limit: int
    ) -> list[dict[str, Any]]:
        return [dict(item) for item in self.approvals.values() if item["status"] == "pending"]

    async def decide_approval(
        self, actor: Principal, approval_id: str, request: ApprovalDecisionRequest
    ) -> dict[str, Any]:
        item = self.approvals[approval_id]
        if item["binding_hash"] != request.binding_hash:
            raise RuntimeFault("APPROVAL_BINDING_MISMATCH", 409)
        item["status"] = "approved" if request.decision == "approve" else "rejected"
        item["revision"] += 1
        run_id = item["run_id"]
        self._emit(run_id, "approval.decided", {"approval_id": approval_id, "decision": request.decision})
        if request.decision == "approve":
            self.runs[run_id]["status"] = "queued"
            self.queue.append(run_id)
        return dict(item)

    async def begin_dispatch(
        self, actor: Principal, owner: str, operation_id: str
    ) -> DispatchPermit:
        op = self.operations[operation_id]
        appr = self.approvals[op.approval_id]
        if appr["status"] != "approved":
            raise ExecutionSuspended(operation_id)
        self._seq += 1
        return DispatchPermit(
            operation=op,
            attempt_id=f"watt-{self._seq}",
            deadline_at=datetime.now(UTC) + timedelta(seconds=30),
        )

    async def record_write_result(
        self, permit: DispatchPermit, result: ExternalWriteResult, output_error: str | None
    ) -> ToolReceipt:
        receipt = ToolReceipt(
            operation_id=permit.operation.operation_id,
            attempt_id=permit.attempt_id,
            status=ReceiptState.SUCCEEDED,
            args_hash=permit.operation.arguments.content_hash,
            external_reference=result.external_reference,
            data=result.data,
            error_code=output_error,
            cost_status="not_billable",
        )
        self.operations[permit.operation.operation_id] = permit.operation.model_copy(
            update={"state": "succeeded", "receipt": receipt, "output_error": output_error}
        )
        return receipt

    async def mark_write_unknown(self, permit: DispatchPermit) -> None:
        self.operations[permit.operation.operation_id] = permit.operation.model_copy(
            update={"state": "unknown"}
        )


def _candidate(run: ClaimedRun, answer: str) -> AnswerCandidate:
    task = TaskState(objective=run.request.message, source_turn_id=run.run_id, completed_items=("ok",))
    payload = {
        "answer": answer,
        "answer_kind": "answer",
        "task_outcome": "achieved",
        "task": task.model_dump(mode="json"),
    }
    return AnswerCandidate(
        draft_id=f"draft-{run.run_id}",
        model_call_id=f"call-{run.run_id}",
        model_attempt_id=f"att-{run.run_id}",
        answer=answer,
        answer_kind="answer",
        task_outcome="achieved",
        task=task,
        validation=ValidationReport(
            validator_ref=run.manifest.spec.completion_validator_ref,
            input_hash=canonical_hash(payload),
            verdict="pass",
            checks={"verified": True},
            checked_at=datetime.now(UTC),
        ),
    )


class _AssistantEngine:
    def __init__(self, reads: ReadCoordinator) -> None:
        self.reads = reads

    def observed_manifest_hash(self, manifest: ReleaseManifest) -> str:
        return manifest.content_hash()

    async def execute(self, run: ClaimedRun) -> AnswerCandidate:
        # 1. 验证越权隔离：assistant 不能调用 ticket_demo 的 get_ticket。
        with pytest.raises(RuntimeFault) as exc:
            await self.reads.execute(run, "worker-dual", "get_ticket", "cross-call-1", {"ticket_id": "TKT-0001"})
        assert exc.value.code == "TOOL_NOT_REGISTERED"

        # 2. 正常调用自身白名单内的 lookup_faq。
        receipt = await self.reads.execute(run, "worker-dual", "lookup_faq", "faq-1", {"topic": "sla"})
        data = cast(dict[str, Any], receipt.data)
        return _candidate(run, f"FAQ:{data['answer']}")


class _TicketEngine:
    def __init__(self, reads: ReadCoordinator, writes: WriteCoordinator) -> None:
        self.reads = reads
        self.writes = writes

    def observed_manifest_hash(self, manifest: ReleaseManifest) -> str:
        return manifest.content_hash()

    async def suspension_proof(self, run: ClaimedRun, operation_id: str) -> SuspensionProof:
        return SuspensionProof(
            run_id=run.run_id,
            operation_id=operation_id,
            manifest_hash=run.manifest.content_hash(),
            checkpoint_ref=f"ckpt-{run.run_id}",
            interrupt_ref=f"intr-{operation_id}",
        )

    async def execute(self, run: ClaimedRun) -> AnswerCandidate:
        # 1. 验证越权隔离：ticket_demo 不能调用 assistant 的 lookup_faq。
        with pytest.raises(RuntimeFault) as exc:
            await self.reads.execute(run, "worker-dual", "lookup_faq", "cross-call-2", {"topic": "sla"})
        assert exc.value.code == "TOOL_NOT_REGISTERED"

        # 2. 走真实 WriteCoordinator.execute：未审批时挂起，批准后恢复并完成真实写与读回。
        write_receipt = await self.writes.execute(
            run,
            "worker-dual",
            "create_ticket",
            "create-tkt-1",
            {"title": "生产告警排查", "priority": "high"},
            canonical_hash({"plan": "create-ticket"}),
        )
        created = cast(dict[str, Any], write_receipt.data)
        read_receipt = await self.reads.execute(
            run, "worker-dual", "get_ticket", "read-tkt-1", {"ticket_id": created["ticket_id"]}
        )
        fetched = cast(dict[str, Any], read_receipt.data)
        return _candidate(run, f"CREATED:{fetched['ticket_id']}:{fetched['title']}")


@pytest.mark.asyncio
async def test_dual_business_isolation_approval_and_sse_e2e() -> None:
    root = Path.cwd().resolve()
    ticket_store = TicketStore()

    # 通过统一插件机制加载 assistant 与 ticket_demo，业务代码零侵入核心。
    assistant_plugin = load_plugins(("domains.assistant.plugin:plugin",), search_root=root)[0]
    ticket_plugin = build_ticket_plugin(ticket_store)
    all_plugins: tuple[AgentPlugin, ...] = (assistant_plugin, ticket_plugin)

    assistant_plugins = plugins_for_agent(all_plugins, "assistant")
    ticket_plugins = plugins_for_agent(all_plugins, "ticket_demo")

    assistant_reads_list = tuple(t for p in assistant_plugins for t in p.read_tools)
    ticket_reads_list = tuple(t for p in ticket_plugins for t in p.read_tools)
    ticket_writes_list = tuple(t for p in ticket_plugins for t in p.write_tools)

    assistant_manifest = _manifest_from_config(
        root, "config/agents/assistant.json", list(assistant_reads_list)
    )
    ticket_manifest = _manifest_from_config(
        root, "config/agents/ticket_demo.json", [*ticket_reads_list, *ticket_writes_list]
    )

    store = _InMemoryPlatformStore(
        {"assistant": assistant_manifest, "ticket_demo": ticket_manifest}
    )

    assistant_reads = ReadCoordinator(cast(ExecutionLedger, store), assistant_reads_list)
    ticket_reads = ReadCoordinator(cast(ExecutionLedger, store), ticket_reads_list)
    ticket_writes = WriteCoordinator(cast(WriteLedger, store), WriteRegistry(ticket_writes_list))

    registry = AgentRegistry(
        (
            AgentBundle(
                agent_id="assistant",
                profile_name="assistant",
                manifest=assistant_manifest,
                engine=cast(RunEngine, _AssistantEngine(assistant_reads)),
                reads=assistant_reads,
                writes=None,
                extensions=ExtensionChain(),
                context_profile=ContextProfile(
                    history_mode="success_history", summary_prompt_hash="0" * 64
                ),
                agent_path="config/agents/assistant.json",
                agent_file_hash="0" * 64,
                prompt_paths=(),
                prompt_files={},
                prompts={assistant_manifest.spec.release_id: "assistant"},
                rag_enabled=False,
                plugins=assistant_plugins,
                model_profile=None,
            ),
            AgentBundle(
                agent_id="ticket_demo",
                profile_name="ticket_demo",
                manifest=ticket_manifest,
                engine=cast(RunEngine, _TicketEngine(ticket_reads, ticket_writes)),
                reads=ticket_reads,
                writes=ticket_writes,
                extensions=ExtensionChain(),
                context_profile=ContextProfile(
                    history_mode="success_history", summary_prompt_hash="0" * 64
                ),
                agent_path="config/agents/ticket_demo.json",
                agent_file_hash="0" * 64,
                prompt_paths=(),
                prompt_files={},
                prompts={ticket_manifest.spec.release_id: "ticket_demo"},
                rag_enabled=False,
                plugins=ticket_plugins,
                model_profile=None,
            ),
        )
    )

    app = create_app(
        cast(RuntimeStore, store),
        lambda header: _ACTOR if header == "Bearer demo" else (_ for _ in ()).throw(RuntimeFault("UNAUTHENTICATED", 401)),
        writes=cast(WriteLedger, store),
    )
    headers = {"Authorization": "Bearer demo"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. 同一套 API 分别创建 assistant 与 ticket_demo 会话和 Run。
        sess_a = (await client.post("/api/v1/sessions", headers=headers, json={"agent_id": "assistant"})).json()["session_id"]
        sess_t = (await client.post("/api/v1/sessions", headers=headers, json={"agent_id": "ticket_demo"})).json()["session_id"]

        run_a = (
            await client.post(
                f"/api/v1/sessions/{sess_a}/runs",
                headers=headers,
                json={"request_id": "req-a-1", "expected_revision": 0, "message": "查 SLA"},
            )
        ).json()["run_id"]
        run_t = (
            await client.post(
                f"/api/v1/sessions/{sess_t}/runs",
                headers=headers,
                json={"request_id": "req-t-1", "expected_revision": 0, "message": "建高优工单"},
            )
        ).json()["run_id"]

        # 2. 第一轮 Worker 调度：assistant 直接完成，ticket_demo 审批挂起且沙箱写入次数仍为 0。
        worker_1 = Worker(cast(RuntimeStore, store), registry, identity="worker-dual")
        store.bind_worker(worker_1)
        await worker_1.serve()

        assert (await client.get(f"/api/v1/runs/{run_a}", headers=headers)).json()["status"] == "succeeded"
        assert (await client.get(f"/api/v1/runs/{run_t}", headers=headers)).json()["status"] == "waiting_approval"
        assert ticket_store.write_count == 0

        # 3. 精确审批批准后，第二轮 Worker 调度恢复执行并完成真实写入（计数严格为 1）。
        pending = (await client.get("/api/v1/approvals", headers=headers)).json()["items"]
        assert len(pending) == 1
        appr = pending[0]
        decision = await client.post(
            f"/api/v1/approvals/{appr['approval_id']}/decisions",
            headers=headers,
            json={
                "request_id": "dec-1",
                "binding_hash": appr["binding_hash"],
                "expected_revision": appr["revision"],
                "decision": "approve",
            },
        )
        assert decision.status_code == 200

        worker_2 = Worker(cast(RuntimeStore, store), registry, identity="worker-dual")
        store.bind_worker(worker_2)
        await worker_2.serve()

        ticket_run_view = (await client.get(f"/api/v1/runs/{run_t}", headers=headers)).json()
        assert ticket_run_view["status"] == "succeeded"
        assert ticket_run_view["result"]["answer"] == "CREATED:TKT-0001:生产告警排查"
        assert ticket_store.write_count == 1

        # 4. 两个业务各自通过 SSE 完整回放并释放连接租约。
        sse_a = await client.get(f"/api/v1/runs/{run_a}/events", headers=headers)
        assert sse_a.status_code == 200
        assert "event: run.accepted" in sse_a.text
        assert "event: run.completed" in sse_a.text
        assert "高优先级工单 2 小时内响应" in sse_a.text

        sse_t = await client.get(f"/api/v1/runs/{run_t}/events", headers=headers)
        assert sse_t.status_code == 200
        assert "event: approval.requested" in sse_t.text
        assert "event: approval.decided" in sse_t.text
        assert "event: run.completed" in sse_t.text
        assert "TKT-0001" in sse_t.text
        assert len(store.released_sse_leases) == 2
