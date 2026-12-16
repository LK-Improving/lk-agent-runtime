from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from urllib.parse import parse_qs

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from server.auth import AuthenticationError, MockIdentityProvider

MAX_INSPECT_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB 上限，防止超大请求体 OOM


class IdentityMiddleware:
    """在读请求体、获取会话锁和启动 SSE 前完成认证。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (scope["method"] == "GET" and scope["path"] == "/health"):
            await self.app(scope, receive, send)
            return

        provider = scope["app"].state.container.identity_provider
        if provider is None:
            await JSONResponse({"error": "AUTH_UNAVAILABLE"}, status_code=503)(scope, receive, send)
            return

        headers = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
        try:
            if len(headers) != 1:
                raise AuthenticationError
            match = re.fullmatch(rb"Bearer ([A-Za-z0-9._-]+)", headers[0], re.IGNORECASE)
            if not match:
                raise AuthenticationError
            if isinstance(provider, MockIdentityProvider):
                peer = scope.get("client")
                if not peer or peer[0] not in {"127.0.0.1", "::1"}:
                    raise AuthenticationError
            identity = await provider.authenticate(match[1].decode("ascii"))
        except AuthenticationError:
            await JSONResponse(
                {"error": "UNAUTHENTICATED", "message": "请提供有效的 Bearer 凭证"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )(scope, receive, send)
            return

        scope.setdefault("state", {})["identity"] = identity
        await self.app(scope, receive, send)


class BaseSessionLockManager(ABC):
    """同会话并发锁管理器抽象（默认单机内存实现，Phase 3 可无缝替换为 Redis 分布式锁）。"""

    @abstractmethod
    async def acquire(self, session_id: str, wait_seconds: float = 0.0) -> bool:
        """尝试获取指定 session_id 的独占锁；超时或冲突返回 False。"""

    @abstractmethod
    async def release(self, session_id: str) -> None:
        """释放指定 session_id 的独占锁。"""

    @abstractmethod
    def active_sessions(self) -> list[str]:
        """返回当前正持有锁的会话 ID 列表（用于观测与调试）。"""


class InMemorySessionLockManager(BaseSessionLockManager):
    """基于 asyncio.Lock + 引用计数的零泄漏单机同会话并发锁。"""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._refcounts: dict[str, int] = {}
        self._active: set[str] = set()

    def _retain(self, session_id: str) -> asyncio.Lock:
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
            self._refcounts[session_id] = 0
        self._refcounts[session_id] += 1
        return lock

    def _drop_ref(self, session_id: str) -> None:
        count = self._refcounts.get(session_id, 0) - 1
        if count <= 0:
            self._refcounts.pop(session_id, None)
            self._locks.pop(session_id, None)
        else:
            self._refcounts[session_id] = count

    async def acquire(self, session_id: str, wait_seconds: float = 0.0) -> bool:
        # 快速失败模式（wait_seconds <= 0）：同会话有在途请求时原子拒绝，无任何等待
        if wait_seconds <= 0.0:
            if session_id in self._active:
                return False
            lock = self._retain(session_id)
            if lock.locked():
                self._drop_ref(session_id)
                return False
            await lock.acquire()
            self._active.add(session_id)
            return True

        lock = self._retain(session_id)
        try:
            await asyncio.wait_for(lock.acquire(), timeout=wait_seconds)
        except TimeoutError:
            self._drop_ref(session_id)
            return False
        self._active.add(session_id)
        return True

    async def release(self, session_id: str) -> None:
        self._active.discard(session_id)
        lock = self._locks.get(session_id)
        if lock is not None and lock.locked():
            lock.release()
        self._drop_ref(session_id)

    def active_sessions(self) -> list[str]:
        return sorted(self._active)


class BaseSessionCancelManager(ABC):
    """同会话在途执行取消信号管理器抽象（默认单机内存实现，多副本可替换为 Redis Pub/Sub）。"""

    @abstractmethod
    def register(self, session_id: str) -> asyncio.Event:
        """为即将执行的会话注册一个新的取消事件。"""

    @abstractmethod
    def cancel(self, session_id: str) -> bool:
        """向指定会话的在途执行发送取消信号；无在途任务返回 False。"""

    @abstractmethod
    def unregister(self, session_id: str, event: asyncio.Event | None = None) -> None:
        """执行结束或断开时清理该会话的取消事件。"""

    @abstractmethod
    def active_sessions(self) -> list[str]:
        """返回当前处于可取消运行中的会话 ID 列表。"""


class InMemorySessionCancelManager(BaseSessionCancelManager):
    """基于 asyncio.Event 的单机同会话在途任务取消管理器。"""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}

    def register(self, session_id: str) -> asyncio.Event:
        ev = asyncio.Event()
        self._events[session_id] = ev
        return ev

    def cancel(self, session_id: str) -> bool:
        ev = self._events.get(session_id)
        if ev is None:
            return False
        ev.set()
        return True

    def unregister(self, session_id: str, event: asyncio.Event | None = None) -> None:
        current = self._events.get(session_id)
        if current is None:
            return
        if event is None or current is event:
            self._events.pop(session_id, None)

    def active_sessions(self) -> list[str]:
        return sorted(self._events.keys())


class SessionConcurrencyLockMiddleware:
    """纯 ASGI 同会话并发锁中间件。

    设计要点：
    1. 使用纯 ASGI 接口（而非 Starlette BaseHTTPMiddleware），避免缓冲 SSE 响应流，
       且确保锁在整个 StreamingResponse 流式推送期间持续持有，直至流结束或客户端断开才释放。
    2. 按优先级从 Header (`X-Session-Id`) -> Query (`session_id`) -> JSON Body (`session_id`)
       提取会话 ID，并通过缓存重放 `receive` 保证下游 FastAPI 路由正常解析请求体。
    3. 冲突时返回标准 HTTP 409 Conflict JSON，不同 session_id 之间完全并行无阻塞。
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        lock_manager: BaseSessionLockManager,
        wait_seconds: float = 0.0,
        protected_path_prefixes: Iterable[str] = ("/api/v1/chat", "/api/v1/resume"),
        protected_methods: Iterable[str] = ("POST", "PUT", "PATCH", "DELETE"),
    ) -> None:
        self.app = app
        self.lock_manager = lock_manager
        self.wait_seconds = wait_seconds
        self.protected_path_prefixes = tuple(protected_path_prefixes)
        self.protected_methods = {m.upper() for m in protected_methods}

    def _should_guard(self, scope: Scope) -> bool:
        if scope.get("type") != "http":
            return False
        method = str(scope.get("method", "")).upper()
        if method not in self.protected_methods:
            return False
        path = str(scope.get("path", ""))
        return any(path.startswith(prefix) for prefix in self.protected_path_prefixes)

    @staticmethod
    def _get_header(scope: Scope, target_name: bytes) -> str | None:
        for raw_key, raw_val in scope.get("headers", []):
            if raw_key.lower() == target_name:
                decoded = raw_val.decode("latin-1").strip()
                if decoded:
                    return decoded
        return None

    @staticmethod
    def _get_query_param(scope: Scope, name: str) -> str | None:
        raw_qs = scope.get("query_string", b"")
        if not raw_qs:
            return None
        parsed = parse_qs(raw_qs.decode("latin-1"))
        values = parsed.get(name)
        if values and values[0].strip():
            return values[0].strip()
        return None

    async def _read_body_and_build_replay(self, receive: Receive) -> tuple[bytes, Receive]:
        chunks: list[bytes] = []
        total = 0
        more_body = True

        while more_body:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                break
            body_part = message.get("body", b"")
            if body_part:
                total += len(body_part)
                if total <= MAX_INSPECT_BODY_BYTES:
                    chunks.append(body_part)
            more_body = bool(message.get("more_body", False))

        full_body = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": full_body,
                    "more_body": False,
                }
            # 后续由真实 receive 透传客户端断开（http.disconnect）等控制帧
            return await receive()

        return full_body, replay_receive

    async def _extract_session_id(
        self,
        scope: Scope,
        receive: Receive,
    ) -> tuple[str | None, Receive]:
        # 1. Header 快速路径（零 Body 读取开销）
        header_sid = self._get_header(scope, b"x-session-id")
        if header_sid:
            return header_sid, receive

        # 2. Query 参数快速路径
        query_sid = self._get_query_param(scope, "session_id")
        if query_sid:
            return query_sid, receive

        # 3. JSON Body 读取并重放
        content_type = (self._get_header(scope, b"content-type") or "").lower()
        if "application/json" not in content_type:
            return None, receive

        body_bytes, replay_receive = await self._read_body_and_build_replay(receive)
        if not body_bytes:
            return None, replay_receive

        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, replay_receive

        if isinstance(payload, dict):
            raw_sid = payload.get("session_id")
            if isinstance(raw_sid, str) and raw_sid.strip():
                return raw_sid.strip(), replay_receive
        return None, replay_receive

    @staticmethod
    async def _send_conflict_response(send: Send, session_id: str) -> None:
        payload = json.dumps(
            {
                "error": "SESSION_CONCURRENT_CONFLICT",
                "message": (
                    f"会话 '{session_id}' 当前有正在执行中的请求，"
                    "同会话禁止并发写入，请等待当前响应结束后再试。"
                ),
                "session_id": session_id,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 409,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"x-session-id", session_id.encode("utf-8")),
                    (b"x-session-lock", b"conflict"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._should_guard(scope):
            await self.app(scope, receive, send)
            return

        session_id, downstream_receive = await self._extract_session_id(scope, receive)
        if not session_id:
            await self.app(scope, downstream_receive, send)
            return

        acquired = await self.lock_manager.acquire(session_id, wait_seconds=self.wait_seconds)
        if not acquired:
            await self._send_conflict_response(send, session_id)
            return

        async def wrapped_send(message: Message) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-session-lock", b"acquired"))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, downstream_receive, wrapped_send)
        finally:
            await self.lock_manager.release(session_id)
