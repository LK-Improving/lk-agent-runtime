from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config.settings import Settings
from core.checkpoint import BaseCheckpointStore
from core.context import RuntimeContext
from core.engine import GraphEngine
from core.llm import LLMClient
from core.observability import Tracer
from core.prompts import PromptManager
from server.auth import AuthenticatedIdentity, IdentityProvider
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
    identity_provider: IdentityProvider | None = None


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


ContainerDep = Annotated[ServiceContainer, Depends(get_container)]


def get_runtime_context(
    request: Request,
    _credentials: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
) -> RuntimeContext:
    """HTTPBearer 声明接口凭证格式，身份只取自外层中间件的验证结果。"""
    identity: AuthenticatedIdentity = request.state.identity
    session_id = (
        request.path_params.get("session_id") or request.headers.get("X-Session-Id") or ""
    ).strip()
    return RuntimeContext(
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        roles=identity.tenant_roles,
        **({"session_id": session_id} if session_id else {}),
    )


RuntimeContextDep = Annotated[RuntimeContext, Depends(get_runtime_context)]
