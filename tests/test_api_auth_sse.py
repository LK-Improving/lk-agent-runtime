"""API 鉴权、健康检查、请求体保护与 SSE 回放基础测试。"""

from datetime import UTC, datetime
from typing import Any, cast

import httpx
import pytest
from agent_runtime.bootstrap.api import create_app
from agent_runtime.contracts.hashing import RunRequest
from agent_runtime.contracts.runtime import (
    Principal,
    RuntimeFault,
    RuntimeStore,
    RunView,
    SessionRequest,
)

_ACTOR = Principal(
    tenant_id="tenant-a",
    subject_id="user-1",
    application_id="app-1",
    roles=frozenset({"user"}),
)


class _StubRuntimeStore:
    def __init__(self, *, ready: bool = True, events: list[dict[str, Any]] | None = None) -> None:
        self.ready = ready
        self._events = events or []
        self.released_leases: list[str] = []
        self.renewed_leases: list[str] = []

    async def health(self) -> dict[str, Any]:
        return {
            "database": True,
            "schema": True,
            "worker_registered": self.ready,
            "worker_fresh": self.ready,
            "checkpoint": True,
        }

    async def admit_read(self, actor: Principal) -> None:
        return None

    async def create_session(self, actor: Principal, request: SessionRequest) -> str:
        return f"sess-{request.agent_id}"

    async def create_run(self, actor: Principal, session_id: str, request: RunRequest) -> RunView:
        return self._run_view(run_id="run-1", session_id=session_id, status="queued")

    async def get_run(self, actor: Principal, run_id: str) -> RunView:
        return self._run_view(run_id=run_id, session_id="sess-assistant", status="succeeded")

    async def events(self, actor: Principal, run_id: str, after_seq: int) -> list[dict[str, Any]]:
        return [event for event in self._events if int(event["seq"]) > after_seq]

    async def acquire_sse(self, actor: Principal) -> str:
        return "lease-1"

    async def renew_sse(self, actor: Principal, lease_id: str) -> None:
        self.renewed_leases.append(lease_id)

    async def release_sse(self, lease_id: str) -> None:
        self.released_leases.append(lease_id)

    @staticmethod
    def _run_view(*, run_id: str, session_id: str, status: str) -> RunView:
        digest = "a" * 64
        return RunView(
            run_id=run_id,
            session_id=session_id,
            status=status,
            revision=1,
            release_id="rel-1",
            manifest_hash=digest,
            environment_profile_hash=digest,
            cancel_requested=False,
            recovery_required=False,
            created_at=datetime.now(UTC),
        )


def _auth(header: str | None) -> Principal:
    if header != "Bearer valid-token":
        raise RuntimeFault("UNAUTHENTICATED", 401)
    return _ACTOR


@pytest.mark.asyncio
async def test_health_endpoints() -> None:
    ready_app = create_app(cast(RuntimeStore, _StubRuntimeStore(ready=True)), _auth)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=ready_app), base_url="http://test"
    ) as client:
        assert (await client.get("/api/health/live")).json() == {"live": True}
        res = await client.get("/api/health/ready")
        assert res.status_code == 200
        assert res.json() == {"ready": True}

    unready_app = create_app(cast(RuntimeStore, _StubRuntimeStore(ready=False)), _auth)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unready_app), base_url="http://test"
    ) as client:
        res = await client.get("/api/health/ready")
        assert res.status_code == 503
        assert res.json() == {"ready": False}


@pytest.mark.asyncio
async def test_auth_validation_and_body_limit() -> None:
    app = create_app(cast(RuntimeStore, _StubRuntimeStore()), _auth)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        unauth = await client.post("/api/v1/sessions", json={"agent_id": "assistant"})
        assert unauth.status_code == 401
        assert unauth.json() == {"code": "UNAUTHENTICATED"}

        headers = {"Authorization": "Bearer valid-token"}
        bad_input = await client.post(
            "/api/v1/sessions",
            headers=headers,
            json={"agent_id": "assistant", "unknown_secret": "should-not-echo"},
        )
        assert bad_input.status_code == 422
        assert bad_input.json()["code"] == "INVALID_REQUEST"
        assert "should-not-echo" not in bad_input.text

        created = await client.post(
            "/api/v1/sessions", headers=headers, json={"agent_id": "assistant"}
        )
        assert created.status_code == 201
        assert created.json() == {"session_id": "sess-assistant", "revision": 0}

        accepted = await client.post(
            "/api/v1/sessions/sess-assistant/runs",
            headers=headers,
            json={"request_id": "req-1", "expected_revision": 0, "message": "hello"},
        )
        assert accepted.status_code == 202
        assert accepted.json()["events_url"] == "/api/v1/runs/run-1/events"

        oversized = await client.post(
            "/api/v1/sessions/sess-assistant/runs",
            headers=headers,
            content=b"x" * 270000,
        )
        assert oversized.status_code == 413
        assert oversized.json() == {"code": "REQUEST_TOO_LARGE"}


@pytest.mark.asyncio
async def test_sse_replay_cursor_and_revocation() -> None:
    store = _StubRuntimeStore(
        events=[
            {"seq": 1, "type": "run.accepted", "payload": {}},
            {"seq": 2, "type": "run.completed", "payload": {"status": "succeeded"}},
        ]
    )
    app = create_app(cast(RuntimeStore, store), _auth)
    headers = {"Authorization": "Bearer valid-token"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        bad_cursor = await client.get(
            "/api/v1/runs/run-1/events",
            headers={**headers, "Last-Event-ID": "not-a-number"},
        )
        assert bad_cursor.status_code == 422
        assert bad_cursor.json() == {"code": "INVALID_EVENT_CURSOR"}

        stream = await client.get("/api/v1/runs/run-1/events", headers=headers)
        assert stream.status_code == 200
        assert "id: 1\nevent: run.accepted\n" in stream.text
        assert "id: 2\nevent: run.completed\n" in stream.text
        assert store.released_leases == ["lease-1"]

    # 模拟流式推送中途撤权：首条事件复查即失败，不泄露缓存事件正文且释放租约。
    calls = 0

    def revoking_auth(header: str | None) -> Principal:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise RuntimeFault("TOKEN_REVOKED", 403)
        return _auth(header)

    revoked_store = _StubRuntimeStore(
        events=[
            {"seq": 1, "type": "answer.delta", "payload": {"delta": "secret-chunk"}},
            {"seq": 2, "type": "run.completed", "payload": {}},
        ]
    )
    revoked_app = create_app(cast(RuntimeStore, revoked_store), revoking_auth)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=revoked_app), base_url="http://test"
    ) as client:
        res = await client.get("/api/v1/runs/run-1/events", headers=headers)
        assert res.status_code == 200
        assert "secret-chunk" not in res.text
        assert revoked_store.released_leases == ["lease-1"]
