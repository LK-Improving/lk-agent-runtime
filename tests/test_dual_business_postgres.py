"""双业务真实 PG 回归。显式设置 AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN 后才运行。

目标须为 127.0.0.1 上预先创建的专用 agent_runtime_dual_business_test 数据库。
用例显式安装核心与 checkpoint schema，保留测试记录供排查。
"""

import asyncio
import json
import os
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copy2
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest
import uvicorn
from agent_runtime.adapters.evaluation_http import TERMINALS, HTTPEvaluationAPI
from agent_runtime.adapters.local_process import current_process
from agent_runtime.bootstrap import assembly as assembly_module
from agent_runtime.bootstrap.assembly import DevelopmentAssembly
from agent_runtime.bootstrap.checkpoints import saver, setup
from agent_runtime.bootstrap.event_loop import run
from agent_runtime.bootstrap.migrate import migrate
from agent_runtime.bootstrap.providers import ModelRuntime
from agent_runtime.bootstrap.server import application
from agent_runtime.contracts.evaluation_contexts import EvaluationLimits
from agent_runtime.contracts.events import RuntimeEvent
from agent_runtime.contracts.execution import ExecutionProfile
from agent_runtime.contracts.hashing import RunRequest
from agent_runtime.contracts.models import ModelResult, ModelUsage, PreparedModelRequest
from agent_runtime.contracts.runtime import EvaluationRequest, SessionRequest
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.runtime.worker import Worker
from psycopg.conninfo import make_conninfo

from domains.ticket_demo import plugin as ticket_domain
from domains.ticket_demo.tools import TicketStore

pytestmark = pytest.mark.integration

_ASSISTANT_MESSAGE = "查询高优先级工单的响应时限"
_TICKET_MESSAGE = "创建一张高优先级测试工单"
_TICKET_ARGS = {"title": "双业务回归工单", "priority": "high"}


class ScriptedModel:
    """代替供应商端口，答案取自实际送到模型的工具回执。"""

    def __init__(self) -> None:
        self.requests: dict[str, list[PreparedModelRequest]] = {
            _ASSISTANT_MESSAGE: [],
            _TICKET_MESSAGE: [],
        }

    async def complete(self, request: PreparedModelRequest) -> ModelResult:
        messages = request.messages.as_object_array()
        question = next(message["content"] for message in messages if message["role"] == "user")
        self.requests[question].append(request)
        is_ticket = question == _TICKET_MESSAGE
        tool_name, args = ("create_ticket", _TICKET_ARGS) if is_ticket else (
            "lookup_faq", {"topic": "sla"},
        )
        call_id = f"call-{tool_name}"
        results = [message for message in messages if message["role"] == "tool"]
        answer = None
        calls = []
        if results:
            (result,) = results
            assert result["tool_call_id"] == call_id
            receipt = json.loads(result["content"])
            assert receipt["status"] == "succeeded"
            data = receipt["data"]
            text = f"已创建 {data['ticket_id']}：{data['title']}" if is_ticket else data["answer"]
            answer = json.dumps(
                {"answer": text, "answer_kind": "answer", "task_outcome": "achieved"},
                ensure_ascii=False,
            )
        else:
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
        return ModelResult(
            model=request.route.model,
            content=answer,
            tool_calls=JsonSnapshot.capture(calls),
            finish_reason="tool_calls" if calls else "stop",
            request_id=None,
            usage=ModelUsage(input_tokens=10, output_tokens=10),
            model_call_id=request.model_call_id,
            model_attempt_id=request.model_attempt_id,
            request_fingerprint=request.fingerprint(),
        )


def _configure_workspace(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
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
        pytest.fail("真实 PG 回归只允许显式指定本机专用 agent_runtime_dual_business_test 库", pytrace=False)

    root = Path(__file__).resolve().parents[1]
    for name in (
        "pyproject.toml",
        "uv.lock",
        "migrations/0001_core.sql",
        "config/agents/assistant.json",
        "config/agents/ticket_demo.json",
        "config/prompts/assistant/system.txt",
        "config/prompts/ticket_demo/system.txt",
        "config/prompts/context/summary.txt",
        "config/prompts/runtime/protocol.txt",
    ):
        destination = workspace / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(root / name, destination)

    runner_token, approver_token = uuid4().hex, uuid4().hex
    identity = {
        "tenant_id": f"dual-pg-{uuid4().hex}",
        "application_id": "dual-business-test",
        "resource_scopes": ["synthetic"],
    }
    identities = workspace / "identities.json"
    identities.write_text(json.dumps({
        runner_token: {
            **identity, "subject_id": "runner",
            "roles": ["user", "release_admin", "evaluator", "evaluation_admin"],
        },
        approver_token: {**identity, "subject_id": "approver", "roles": ["approver"]},
    }), encoding="utf-8")
    for key, value in {
        "AGENT_RUNTIME_DATABASE_DSN": make_conninfo(dsn, hostaddr="127.0.0.1"),
        "AGENT_RUNTIME_ENVIRONMENT": "development",
        "AGENT_RUNTIME_AUTH_MODE": "development",
        "AGENT_RUNTIME_DEV_IDENTITY_FILE": str(identities),
        "AGENT_RUNTIME_AGENT_PROFILES": "assistant,ticket_demo",
        "AGENT_RUNTIME_PLUGIN_MODULES": "domains.assistant.plugin:plugin,domains.ticket_demo.plugin:plugin",
        "AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS": "1",
        "AGENT_RUNTIME_ADMISSION_PROFILE_FILE": "",
        "AGENT_RUNTIME_RETENTION_PROFILE_FILE": "",
        "AGENT_RUNTIME_ACTIVATION_DIRECTORY": "",
        "AGENT_RUNTIME_RAG_ENABLED": "false",
        "AGENT_RUNTIME_LANGFUSE_ENABLED": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(workspace)
    monkeypatch.syspath_prepend(str(workspace))
    return runner_token, approver_token


async def _read_events(
    client: httpx.AsyncClient, run_id: str, *, after: int = 0, stop_at: str = "run.completed",
) -> list[RuntimeEvent]:
    """读到指定事件即结束 HTTP 连接，返回可续读的持久序号。"""
    events: list[RuntimeEvent] = []
    fields: dict[str, str] = {}
    async with client.stream(
        "GET", f"/api/v1/runs/{run_id}/events", headers={"Last-Event-ID": str(after)},
    ) as response:
        assert response.status_code == 200, await response.aread()
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line.startswith(":"):
                continue
            if line:
                key, _, value = line.partition(":")
                fields[key] = value.removeprefix(" ")
            elif fields:
                event = RuntimeEvent.model_validate_json(fields["data"])
                assert event.run_id == run_id
                assert fields["id"] == str(event.seq) and fields["event"] == event.type
                assert event.seq == after + len(events) + 1
                events.append(event)
                if event.type == stop_at:
                    return events
                assert event.type not in TERMINALS | {"run.reconciling"}, event
                fields.clear()
    pytest.fail(f"Run {run_id} 的 SSE 在 {stop_at} 之前结束")


async def _exercise_dual_business(
    client: httpx.AsyncClient, assembly: DevelopmentAssembly, approver_token: str,
    tickets: TicketStore, model: ScriptedModel,
) -> None:
    api = HTTPEvaluationAPI(client)
    runs = {}
    for agent_id, message in (("ticket_demo", _TICKET_MESSAGE), ("assistant", _ASSISTANT_MESSAGE)):
        manifest = assembly.registry.get(agent_id).manifest
        release = await client.post(
            f"/api/v1/agents/{agent_id}/releases", json=manifest.model_dump(mode="json"),
        )
        assert release.status_code == 201, release.text
        context = await api.create_context(EvaluationRequest(
            candidate_release_id=release.json()["release_id"],
            dataset_hash="1" * 64,
            gate_policy_version="dual-business-regression@1",
            resource_scopes=frozenset({"synthetic"}),
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
            limits=EvaluationLimits(max_sessions=1, max_runs=1),
        ))
        session = await api.create_session(SessionRequest(
            agent_id=agent_id, evaluation_context_id=context.context_id,
        ))
        queued = await api.create_run(session, RunRequest(
            request_id=f"run-{agent_id}", expected_revision=0, message=message,
        ))
        assert queued.status == "queued"
        runs[agent_id] = queued.run_id

    assistant_run = runs["assistant"]
    ticket_run = runs["ticket_demo"]
    ticket_before = await _read_events(client, ticket_run, stop_at="run.waiting_approval")
    assert (await api.get_run(ticket_run)).status == "waiting_approval"
    assert tickets.write_count == 0
    assistant_events = await _read_events(client, assistant_run)
    assert assistant_events[0].type == "run.accepted"
    assert not any(event.type.startswith("approval.") for event in assistant_events)
    assistant = await api.get_run(assistant_run)
    assert assistant.status == "succeeded"
    assert assistant.result["answer"] == "高优先级工单 2 小时内响应，普通工单 1 个工作日内响应。"
    assert tickets.write_count == 0

    approver = {"Authorization": f"Bearer {approver_token}"}
    approvals = await client.get("/api/v1/approvals", headers=approver)
    assert approvals.status_code == 200, approvals.text
    (approval,) = approvals.json()["items"]
    (required,) = [event for event in ticket_before if event.type == "approval.required"]
    assert approval["approval_id"] == required.payload["approval_id"]
    assert approval["operation_id"] == required.payload["operation_id"]
    assert approval["tool"] == "create_ticket"
    assert approval["arguments"] == _TICKET_ARGS
    decision_url = f"/api/v1/approvals/{approval['approval_id']}/decisions"
    decision = {
        "request_id": "approve-ticket",
        "binding_hash": approval["binding_hash"],
        "expected_revision": approval["revision"],
        "decision": "approve",
    }
    approved = await client.post(decision_url, headers=approver, json=decision)
    assert approved.status_code == 200, approved.text
    assert approved.json()["state"] == "approved"
    replay = await client.post(decision_url, headers=approver, json=decision)
    assert replay.status_code == 200, replay.text
    assert replay.json() == approved.json()

    ticket_after = await _read_events(client, ticket_run, after=ticket_before[-1].seq)
    assert await _read_events(client, ticket_run) == [*ticket_before, *ticket_after]
    event_types = [event.type for event in ticket_after]
    assert event_types.count("approval.decided") == 1
    assert event_types.index("approval.decided") < event_types.index("run.resume_queued")
    (receipt_event,) = [event for event in ticket_after if event.type == "tool.receipt"]
    assert receipt_event.payload["operation_id"] == approval["operation_id"]
    ticket = await api.get_run(ticket_run)
    assert ticket.status == "succeeded"
    assert ticket.result["answer"] == "已创建 TKT-0001：双业务回归工单"
    assert tickets.write_count == 1

    for question, allowed_tools in (
        (_ASSISTANT_MESSAGE, {"lookup_faq", "read_artifact"}),
        (_TICKET_MESSAGE, {"get_ticket", "create_ticket", "read_artifact"}),
    ):
        first, follow_up = model.requests[question]
        for request in (first, follow_up):
            assert {tool["function"]["name"] for tool in request.tools.as_object_array()} == allowed_tools
    ticket_follow_up = model.requests[_TICKET_MESSAGE][-1]
    (tool_result,) = [
        message for message in ticket_follow_up.messages.as_object_array() if message["role"] == "tool"
    ]
    assert json.loads(tool_result["content"])["operation_id"] == approval["operation_id"]


async def _run_regression(
    root: Path, runner_token: str, approver_token: str, tickets: TicketStore, model: ScriptedModel,
) -> None:
    await migrate(root)
    await setup(root)
    owner = uuid4().hex
    assembly = DevelopmentAssembly(root, owner=owner, checkpointer=None)
    assert assembly.model_ready, "双业务测试的执行配置或锁定依赖未就绪"
    assembly.store.process_identity = current_process()
    async with saver(assembly.settings.database_dsn.get_secret_value()) as checkpoint:
        assembly.attach_checkpointer(checkpoint)
        worker = Worker(
            assembly.store, assembly.registry, identity=owner,
            version_observer=assembly.observe_execution_version,
        )
        server = uvicorn.Server(uvicorn.Config(application(), log_level="warning", lifespan="on"))
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            async with asyncio.TaskGroup() as tasks:
                server_task = tasks.create_task(server.serve(sockets=[listener]))
                worker_task = tasks.create_task(worker.serve())
                try:
                    async with asyncio.timeout(90), httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=20,
                        headers={"Authorization": f"Bearer {runner_token}"},
                    ) as client:
                        while True:
                            if server.started:
                                break
                            await asyncio.sleep(0.05)
                        while True:
                            if (await client.get("/api/health/ready")).status_code == 200:
                                break
                            await asyncio.sleep(0.1)
                        await _exercise_dual_business(client, assembly, approver_token, tickets, model)
                finally:
                    worker.stop_claiming()
                    server.should_exit = True
                    async with asyncio.timeout(15):
                        await asyncio.gather(worker_task, server_task)


def test_dual_business_postgres_approval_and_sse_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner_token, approver_token = _configure_workspace(tmp_path, monkeypatch)
    tickets = TicketStore()
    monkeypatch.setattr(ticket_domain, "plugin", ticket_domain.build_ticket_plugin(tickets))
    model = ScriptedModel()
    profile = ExecutionProfile.model_validate({
        "route": {
            "provider": "synthetic", "model": "dual-business-fixture",
            "adapter_ref": "fixture@1", "configuration_hash": "2" * 64,
            "max_output_tokens": 256, "context_window_tokens": 32768,
            "capabilities": ["tool_calling"], "capabilities_verified": True,
        },
        "budget": {
            "version": "bounded-estimate-standard@1", "max_input_tokens": 16000,
            "max_output_tokens": 256, "max_total_tokens": 32000, "execution_budget_ms": 120000,
        },
    })
    model_runtime = ModelRuntime(profile, model, None, lambda: True)
    monkeypatch.setattr(assembly_module, "load_model_runtime", lambda *_a, **_kw: model_runtime)
    run(_run_regression(tmp_path, runner_token, approver_token, tickets, model))
