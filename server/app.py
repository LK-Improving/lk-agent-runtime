from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI

from config.settings import Settings, get_settings
from core.checkpoint import BaseCheckpointStore, create_checkpoint_store
from core.engine import GraphEngine
from core.llm import LLMClient
from core.observability import Tracer, create_tracer
from core.prompts import PromptManager
from core.registry import registry
from domain.bootstrap import build_business_assembly
from server.auth import create_identity_provider
from server.chat import router as chat_router
from server.dependencies import ServiceContainer, get_runtime_context
from server.middleware import (
    BaseSessionCancelManager,
    BaseSessionLockManager,
    IdentityMiddleware,
    InMemorySessionCancelManager,
    InMemorySessionLockManager,
    SessionConcurrencyLockMiddleware,
)
from server.resume import router as resume_router


def create_app(
    settings: Settings | None = None,
    *,
    mock_mode: bool | None = None,
    checkpoint_store: BaseCheckpointStore | None = None,
    tracer: Tracer | None = None,
    lock_manager: BaseSessionLockManager | None = None,
    cancel_manager: BaseSessionCancelManager | None = None,
    llm_client: LLMClient | None = None,
    files_store: Any = None,
    auto_create_tables: bool = False,
) -> FastAPI:
    """构建 FastAPI 服务实例（支持生产 uvicorn 启动与单测依赖注入）。"""
    effective_settings = settings or get_settings()
    prompts = PromptManager(effective_settings.prompts_path)
    resolved_mock_mode = (
        effective_settings.llm_mock_mode if mock_mode is None else mock_mode
    )
    store = checkpoint_store or create_checkpoint_store(effective_settings)
    obs_tracer = tracer or create_tracer(effective_settings)
    session_locks = lock_manager or InMemorySessionLockManager()
    session_cancels = cancel_manager or InMemorySessionCancelManager()

    # 按需安全加载 extensions/（即使整个 extensions/ 目录被裁剪删除也不影响主服务运行）
    extension_manager: Any = None
    if effective_settings.enabled_extensions_list:
        try:
            from extensions.loader import load_enabled_extensions

            extension_manager = load_enabled_extensions(
                effective_settings,
                registry,
                prompts=prompts,
                tracer=obs_tracer,
            )
        except ImportError:
            extension_manager = None

    assembly = build_business_assembly(mock_mode=resolved_mock_mode)
    if llm_client is None:
        llm = LLMClient.from_settings(
            effective_settings,
            mock_mode=resolved_mock_mode,
            mock_handler=assembly.mock_handler,
        )
    else:
        llm = llm_client
    engine = GraphEngine(
        assembly.graph,
        llm=llm,
        registry=registry,
        prompts=prompts,
        max_steps=effective_settings.engine_max_steps,
        fallback_prompt_name=assembly.fallback_prompt_name,
        checkpoint_store=store,
        tracer=obs_tracer,
        before_run_hooks=(
            extension_manager.context.before_run_hooks if extension_manager is not None else None
        ),
        after_run_hooks=(
            extension_manager.context.after_run_hooks if extension_manager is not None else None
        ),
    )

    container = ServiceContainer(
        settings=effective_settings,
        prompts=prompts,
        llm=llm,
        checkpoint_store=store,
        tracer=obs_tracer,
        engine=engine,
        lock_manager=session_locks,
        cancel_manager=session_cancels,
        extension_manager=extension_manager,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        provider = create_identity_provider(effective_settings)
        application.state.container = container
        prompts.reload()
        await store.initialize(auto_create_tables=auto_create_tables)
        if extension_manager is not None:
            await extension_manager.startup()
        container.identity_provider = provider
        try:
            yield
        finally:
            container.identity_provider = None
            if extension_manager is not None:
                await extension_manager.shutdown()
            await store.close()
            obs_tracer.close()

    application = FastAPI(
        title="lk-agent-runtime API Server",
        version="0.2.0",
        description="轻量自研图编排 Agent 服务：SSE 流式对话、Checkpoint 持久化、人工审批恢复与同会话并发锁。",
        lifespan=lifespan,
    )
    application.state.container = container
    if files_store is not None:
        application.state.files_store = files_store

    # 注册纯 ASGI 同会话并发锁中间件（不缓冲 SSE，且全流式生命周期持锁）
    application.add_middleware(
        SessionConcurrencyLockMiddleware,
        lock_manager=session_locks,
        wait_seconds=effective_settings.session_lock_wait_seconds,
    )

    # Starlette 后注册的中间件先执行，拒绝未认证请求时不触碰会话锁。
    application.add_middleware(IdentityMiddleware)
    protected = [Depends(get_runtime_context)]
    errors = {401: {"description": "缺少或无效的 Bearer 凭证"}}
    application.include_router(chat_router, dependencies=protected, responses=errors)
    application.include_router(resume_router, dependencies=protected, responses=errors)

    # 安全挂载文件上传子路由：若 extensions/files 被裁剪删除，自动跳过不报 ImportError
    with contextlib.suppress(ImportError):
        from server.api.files import router as files_router

        application.include_router(files_router, dependencies=protected, responses=errors)

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


# 供 `uv run uvicorn server.app:app --reload` 直接加载的默认 ASGI 实例
app = create_app()
