"""Step 2 回归测试：插件契约净化、按 agent_id 隔离、多 Agent 注册表与 Worker 路由。"""

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from agent_runtime.bootstrap.server import load_server_settings
from agent_runtime.contracts.context import ContextProfile
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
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
)
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, ToolBinding
from agent_runtime.contracts.state import TaskState, ValidationReport
from agent_runtime.runtime.plugins import load_plugins, plugins_for_agent
from agent_runtime.runtime.registry import AgentBundle, AgentRegistry
from agent_runtime.runtime.worker import Worker


def test_contracts_plugins_has_no_reverse_dependencies() -> None:
    """确保 contracts/plugins.py 保持纯契约，不反向依赖 runtime/tools 或 importlib。"""
    source = Path("packages/agent_runtime/contracts/plugins.py").read_text("utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    forbidden = [
        name
        for name in imports
        if name == "importlib"
        or name.startswith("agent_runtime.runtime")
        or name.startswith("agent_runtime.tools")
        or name.startswith("agent_runtime.bootstrap")
    ]
    assert forbidden == []


def test_load_domain_plugins_and_scope_isolation() -> None:
    loaded = load_plugins(
        ("domains.assistant.plugin:plugin", "domains.knowledge.plugin:plugin")
    )
    assert [p.name for p in loaded] == ["assistant-domain", "knowledge-domain"]
    assert [p.agent_id for p in loaded] == ["assistant", "knowledge"]

    global_plugin = AgentPlugin(name="shared-audit", agent_id=None)
    all_plugins = (global_plugin, *loaded)

    assistant_scoped = plugins_for_agent(all_plugins, "assistant")
    assert [p.name for p in assistant_scoped] == ["shared-audit", "assistant-domain"]

    knowledge_scoped = plugins_for_agent(all_plugins, "knowledge")
    assert [p.name for p in knowledge_scoped] == ["shared-audit", "knowledge-domain"]

    other_scoped = plugins_for_agent(all_plugins, "ticket")
    assert [p.name for p in other_scoped] == ["shared-audit"]

    with pytest.raises(ValueError, match="重复注册插件"):
        load_plugins(("domains.assistant.plugin:plugin", "domains.assistant.plugin:plugin"))


def _make_run(agent_id: str, run_id: str) -> ClaimedRun:
    digest = canonical_hash({"agent_id": agent_id})
    manifest = ReleaseManifest(
        spec=AgentSpec(
            agent_id=agent_id,
            release_id=f"{agent_id}-rel@1",
            graph_template="bounded_tool_agent",
            graph_version="1",
            prompt_ref=f"{agent_id}@1",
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
        run_id=run_id,
        session_id=f"sess-{agent_id}",
        principal=Principal(tenant_id="t1", subject_id="u1", application_id="app1"),
        request=RunRequest(request_id=f"req-{run_id}", expected_revision=0, message=f"hi {agent_id}"),
        manifest=manifest,
        execution_deadline=datetime.now(UTC) + timedelta(minutes=5),
        history=JsonSnapshot.capture([]),
    )


class _TaggedEngine:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.executed: list[str] = []

    def observed_manifest_hash(self, manifest: ReleaseManifest) -> str:
        return manifest.content_hash()

    async def execute(self, run: ClaimedRun) -> AnswerCandidate:
        self.executed.append(run.run_id)
        answer = f"handled-by-{self.tag}"
        task = TaskState(objective=run.request.message, source_turn_id=run.run_id)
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
                checks={"ok": True},
                checked_at=datetime.now(UTC),
            ),
        )


class _MultiRunStore:
    def __init__(self, runs: list[ClaimedRun]) -> None:
        self._runs = list(runs)
        self.completed: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []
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
        if self._runs:
            return self._runs.pop(0)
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
        return 1

    async def started(
        self,
        identity: str,
        run: ClaimedRun,
        observed_manifest_hash: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        return None

    async def complete(
        self,
        identity: str,
        run: ClaimedRun,
        candidate: AnswerCandidate,
        *,
        version_ref: int | None = None,
    ) -> None:
        self.completed.append((run.run_id, candidate.answer))

    async def fail(
        self,
        identity: str,
        run_id: str,
        code: str,
        *,
        version_ref: int | None = None,
    ) -> None:
        self.failed.append((run_id, code))

    async def finish_slot(self, identity: str) -> None:
        return None

    async def release_worker(self, identity: str) -> None:
        return None


def _bundle(run: ClaimedRun, engine: RunEngine) -> AgentBundle:
    agent_id = run.manifest.spec.agent_id
    return AgentBundle(
        agent_id=agent_id,
        profile_name=agent_id,
        manifest=run.manifest,
        engine=engine,
        reads=cast(Any, None),
        writes=None,
        extensions=cast(Any, None),
        context_profile=ContextProfile(
            history_mode="success_history",
            summary_prompt_hash="0" * 64,
        ),
        agent_path=f"config/agents/{agent_id}.json",
        agent_file_hash="0" * 64,
        prompt_paths=(),
        prompt_files={},
        prompts={run.manifest.spec.release_id: "prompt"},
        rag_enabled=False,
        plugins=(),
        model_profile=None,
    )


@pytest.mark.asyncio
async def test_worker_routes_runs_by_agent_id_and_rejects_unregistered() -> None:
    run_assistant = _make_run("assistant", "run-a")
    run_ticket = _make_run("ticket", "run-t")
    run_unknown = _make_run("unknown_biz", "run-u")

    engine_a = _TaggedEngine("assistant")
    engine_t = _TaggedEngine("ticket")
    registry = AgentRegistry(
        (
            _bundle(run_assistant, cast(RunEngine, engine_a)),
            _bundle(run_ticket, cast(RunEngine, engine_t)),
        )
    )
    assert registry.agent_ids == ("assistant", "ticket")
    with pytest.raises(RuntimeFault) as exc:
        registry.get("unknown_biz")
    assert exc.value.code == "AGENT_NOT_REGISTERED"

    store = _MultiRunStore([run_assistant, run_ticket, run_unknown])
    worker = Worker(cast(RuntimeStore, store), registry, identity="multi-worker-1")
    store.bind(worker)

    await worker.serve()

    assert engine_a.executed == ["run-a"]
    assert engine_t.executed == ["run-t"]
    assert store.completed == [
        ("run-a", "handled-by-assistant"),
        ("run-t", "handled-by-ticket"),
    ]
    assert store.failed == [("run-u", "AGENT_NOT_REGISTERED")]


def test_load_server_settings_multi_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config" / "agents").mkdir(parents=True)
    (tmp_path / "config" / "agents" / "assistant.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config" / "agents" / "knowledge.json").write_text("{}", encoding="utf-8")
    (tmp_path / "identities.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("AGENT_RUNTIME_DATABASE_DSN", "postgresql://demo:demo@localhost/demo")
    monkeypatch.setenv("AGENT_RUNTIME_AUTH_MODE", "development")
    monkeypatch.setenv("AGENT_RUNTIME_DEV_IDENTITY_FILE", "identities.json")
    monkeypatch.setenv("AGENT_RUNTIME_AGENT_PROFILES", "assistant, knowledge, assistant")

    settings = load_server_settings(tmp_path)
    assert settings.agent_profiles == ("assistant", "knowledge")
    assert settings.agent_profile == "assistant"

    monkeypatch.delenv("AGENT_RUNTIME_AGENT_PROFILES")
    monkeypatch.setenv("AGENT_RUNTIME_AGENT_PROFILE", "knowledge")
    single = load_server_settings(tmp_path)
    assert single.agent_profiles == ("knowledge",)
    assert single.agent_profile == "knowledge"
