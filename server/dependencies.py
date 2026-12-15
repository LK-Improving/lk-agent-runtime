from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, Request

from config.settings import Settings
from core.checkpoint import BaseCheckpointStore
from core.context import RuntimeContext
from core.engine import GraphEngine
from core.llm import LLMClient
from core.observability import Tracer
from core.prompts import PromptManager
from server.middleware import (
    BaseSessionCancelManager,
    BaseSessionLockManager,
    InMemorySessionCancelManager,
)


@dataclass
class ServiceContainer:
    """FastAPI 应用级共享服务容器（在 lifespan 中初始化与清理）。"""

    settings: Settings
    prompts: PromptManager
    llm: LLMClient
    checkpoint_store: BaseCheckpointStore
    tracer: Tracer
    engine: GraphEngine
    lock_manager: BaseSessionLockManager
    cancel_manager: BaseSessionCancelManager = field(default_factory=InMemorySessionCancelManager)
    extension_manager: Any = None


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


ContainerDep = Annotated[ServiceContainer, Depends(get_container)]


def get_runtime_context(
    request: Request,
    container: ContainerDep,
) -> RuntimeContext:
    """从 HTTP 请求构造可信 RuntimeContext（默认最低权限；生产环境应接入统一网关/JWT鉴权）。"""
    settings = container.settings
    user_id = settings.engine_default_user_id
    roles = list(settings.default_roles_list)
    tenant_id = "default"
    session_id = (request.headers.get("X-Session-Id") or "").strip()

    # 开发调试开关：允许通过请求头注入身份测试 RBAC；生产环境应将 SERVER_ALLOW_HEADER_IDENTITY=false
    if settings.server_allow_header_identity:
        hdr_uid = (request.headers.get("X-User-Id") or "").strip()
        hdr_roles = (request.headers.get("X-User-Roles") or "").strip()
        hdr_tenant = (request.headers.get("X-Tenant-Id") or "").strip()
        if hdr_uid:
            user_id = hdr_uid
        if hdr_roles:
            roles = [r.strip().lower() for r in hdr_roles.split(",") if r.strip()]
        if hdr_tenant:
            tenant_id = hdr_tenant

    kwargs: dict[str, object] = {
        "user_id": user_id,
        "roles": tuple(roles),
        "tenant_id": tenant_id,
    }
    if session_id:
        kwargs["session_id"] = session_id
    return RuntimeContext(**kwargs)  # type: ignore[arg-type]


RuntimeContextDep = Annotated[RuntimeContext, Depends(get_runtime_context)]
