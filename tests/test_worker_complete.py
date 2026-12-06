"""Worker 主流程、版本观察与 PostgresExecutionStore.complete 透传回归测试。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from agent_runtime.adapters.execution_postgres import PostgresExecutionStore
from agent_runtime.adapters.runtime_postgres import PostgresRuntimeStore
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.hashing import RunRequest, canonical_hash
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import (
    AnswerCandidate,
    ClaimedRun,
    Principal,
    RunEngine,
    RuntimeStore,
)
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, ToolBinding
from agent_runtime.contracts.state import TaskState, ValidationReport
from agent_runtime.runtime.worker import Worker


def _claimed_run() -> ClaimedRun:
    digest = canonical_hash({"seed": "worker-test"})
    manifest = ReleaseManifest(
        spec=AgentSpec(
            agent_id="assistant",
            release_id="rel-worker-1",
            graph_template="bounded_tool_agent",
            graph_version="1",
            prompt_ref="assistant@1",
            model_profile_ref="default@1",
            allowed_tools=(ToolBinding(name="lookup", version="1", max_operations_per_run=2),),
            policy_profile_ref="policy@1",
            budget_profile_ref="budget@1",
            memory_profile_ref="memory@1",
            evaluation_profile_ref="eval@1",
            completion_validator_ref="validator@1",
            timeout_profile_ref="timeout@1",
            stream_profile_ref="stream@1",
        ),
        source_revision=None,
        source_tree_hash=digest,
        dependency_lock_hash=digest,
        prompt_hash=digest,
        tool_schema_hashes={"lookup@1": digest},
        model_profile={"provider": "stub"},
        profiles={"environment": {"env": "test"}},
        environment_profile_hash=digest,
    )
    return ClaimedRun(
        run_id="run-worker-1",
        session_id="sess-worker-1",
        principal=Principal(
            tenant_id="tenant-a",
            subject_id="user-1",
            application_id="app-1",
        ),
        request=RunRequest(request_id="req-worker-1", expected_revision=0, message="ping"),
        manifest=manifest,
        execution_deadline=datetime.now(UTC) + timedelta(minutes=5),
        history=JsonSnapshot.capture([]),
    )


def _candidate(run: ClaimedRun) -> AnswerCandidate:
    task = TaskState(objective="ping", source_turn_id=run.run_id, completed_items=("done",))
    validation_payload = {
        "answer": "pong",
        "answer_kind": "answer",
        "task_outcome": "achieved",
        "task": task.model_dump(mode="json"),
    }
    report = ValidationReport(
        validator_ref=run.manifest.spec.completion_validator_ref,
        input_hash=canonical_hash(validation_payload),
        verdict="pass",
        checks={"evidence_complete": True},
        checked_at=datetime.now(UTC),
    )
    return AnswerCandidate(
        draft_id="draft-1",
        model_call_id="call-1",
        model_attempt_id="attempt-1",
        answer="pong",
        answer_kind="answer",
        task_outcome="achieved",
        task=task,
        validation=report,
    )


def _matching_version(manifest: ReleaseManifest) -> ExecutionVersion:
    return ExecutionVersion(
        observed_at=datetime.now(UTC),
        observed_manifest_hash=manifest.content_hash(),
        source_tree_hash=manifest.source_tree_hash,
        dependency_lock_hash=manifest.dependency_lock_hash,
        prompt_hash=manifest.prompt_hash,
        tool_schema_hashes_hash=canonical_hash(manifest.tool_schema_hashes.as_object()),
        model_profile_hash=canonical_hash(manifest.model_profile.as_object()),
        profiles_hash=canonical_hash(manifest.profiles.as_object()),
        environment_profile_hash=manifest.environment_profile_hash,
        configuration_consistent=True,
    )


class _FakeWorkerStore:
    def __init__(self, run: ClaimedRun) -> None:
        self._pending: list[ClaimedRun] = [run]
        self.started_calls: list[tuple[str, int | None]] = []
        self.completed_calls: list[tuple[str, int | None]] = []
        self.failed_calls: list[tuple[str, str, int | None]] = []
        self.version_events: list[str] = []
        self.slot_finished = 0
        self.unregistered = False
        self._worker: Worker | None = None

    def bind(self, worker: Worker) -> None:
        self._worker = worker

    async def register_worker(self, identity: str) -> None:
        return None

    async def heartbeat(self, identity: str) -> None:
        return None

    async def worker_unready(self, identity: str) -> None:
        return None

    async def continue_run(self, identity: str, run_id: str) -> bool:
        return True

    async def claim(self, identity: str) -> ClaimedRun | None:
        if self._pending:
            return self._pending.pop(0)
        if self._worker is not None:
            self._worker.stop_claiming()
        return None

    async def record_execution_version(
        self,
        identity: str,
        run: ClaimedRun,
        phase: str,
        observation: ExecutionVersion | None,
        error_code: str | None = None,
    ) -> int:
        self.version_events.append(phase)
        return len(self.version_events)

    async def started(
        self,
        identity: str,
        run: ClaimedRun,
        observed_manifest_hash: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        self.started_calls.append((observed_manifest_hash, version_ref))

    async def complete(
        self,
        identity: str,
        run: ClaimedRun,
        candidate: AnswerCandidate,
        *,
        version_ref: int | None = None,
    ) -> None:
        self.completed_calls.append((candidate.answer, version_ref))

    async def fail(
        self,
        identity: str,
        run_id: str,
        code: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        self.failed_calls.append((run_id, code, version_ref))

    async def finish_slot(self, identity: str) -> None:
        self.slot_finished += 1

    async def release_worker(self, identity: str) -> None:
        self.unregistered = True


class _FakeEngine:
    def observed_manifest_hash(self, manifest: ReleaseManifest) -> str:
        return manifest.content_hash()

    async def execute(self, run: ClaimedRun) -> AnswerCandidate:
        return _candidate(run)


@pytest.mark.asyncio
async def test_worker_complete_with_version_observer() -> None:
    run = _claimed_run()
    store = _FakeWorkerStore(run)
    worker = Worker(
        cast(RuntimeStore, store),
        cast(RunEngine, _FakeEngine()),
        identity="worker-test-1",
        version_observer=_matching_version,
    )
    store.bind(worker)

    await worker.serve()

    assert store.version_events == ["start", "terminal"]
    assert store.started_calls == [(run.manifest.content_hash(), 1)]
    assert store.completed_calls == [("pong", 2)]
    assert store.failed_calls == []
    assert store.slot_finished == 1
    assert store.unregistered is True


@pytest.mark.asyncio
async def test_worker_fails_when_version_drifts() -> None:
    run = _claimed_run()
    store = _FakeWorkerStore(run)

    def drifted_observer(manifest: ReleaseManifest) -> ExecutionVersion:
        return _matching_version(manifest).model_copy(update={"configuration_consistent": False})

    worker = Worker(
        cast(RuntimeStore, store),
        cast(RunEngine, _FakeEngine()),
        identity="worker-test-2",
        version_observer=drifted_observer,
    )
    store.bind(worker)

    await worker.serve()

    assert store.version_events == ["start", "terminal"]
    assert store.started_calls == []
    assert store.completed_calls == []
    assert store.failed_calls == [(run.run_id, "EXECUTION_VERSION_UNVERIFIED", 2)]
    assert store.slot_finished == 1
    assert store.unregistered is True


@pytest.mark.asyncio
async def test_execution_postgres_complete_forwards_version_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _claimed_run()
    candidate = _candidate(run)
    store = PostgresExecutionStore.__new__(PostgresExecutionStore)

    class _DummyCursor:
        async def fetchone(self) -> None:
            return None

    class _DummyConn:
        async def execute(self, query: str, params: tuple[Any, ...]) -> _DummyCursor:
            return _DummyCursor()

    @asynccontextmanager
    async def _fake_tx() -> AsyncIterator[_DummyConn]:
        yield _DummyConn()

    staged: list[str] = []
    forwarded: list[tuple[str, str, int | None]] = []

    async def _fake_stage(identity: str, claimed: ClaimedRun, cand: AnswerCandidate) -> None:
        staged.append(claimed.run_id)

    async def _fake_super_complete(
        self: PostgresRuntimeStore,
        identity: str,
        claimed: ClaimedRun,
        cand: AnswerCandidate,
        *,
        version_ref: int | None = None,
    ) -> None:
        forwarded.append((identity, claimed.run_id, version_ref))

    monkeypatch.setattr(store, "_transaction", _fake_tx)
    monkeypatch.setattr(store, "stage_answer", _fake_stage)
    monkeypatch.setattr(PostgresRuntimeStore, "complete", _fake_super_complete)

    await store.complete("worker-x", run, candidate, version_ref=7)

    assert staged == [run.run_id]
    assert forwarded == [("worker-x", run.run_id, 7)]
