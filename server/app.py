from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from config.settings import Settings, get_settings
from core.checkpoint import BaseCheckpointStore, create_checkpoint_store
from core.engine import GraphEngine
from core.llm import LLMClient
from core.observability import Tracer, create_tracer
from core.prompts import PromptManager
from core.registry import registry
from domain.graphs.sample_graph import build_sample_graph
from server.chat import router as chat_router
from server.dependencies import ServiceContainer
from server.middleware import (
    BaseSessionCancelManager,
    BaseSessionLockManager,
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
    llm = llm_client or LLMClient.from_settings(effective_settings, mock_mode=mock_mode)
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

    graph = build_sample_graph()
    engine = GraphEngine(
        graph,
        llm=llm,
        registry=registry,
        prompts=prompts,
        max_steps=effective_settings.engine_max_steps,
        fallback_prompt_name="assistant",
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
        application.state.container = container
        prompts.reload()
        await store.initialize(auto_create_tables=auto_create_tables)
        if extension_manager is not None:
            await extension_manager.startup()
        try:
            yield
        finally:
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

    application.include_router(chat_router)
    application.include_router(resume_router)

    # 安全挂载文件上传子路由：若 extensions/files 被裁剪删除，自动跳过不报 ImportError
    with contextlib.suppress(ImportError):
        from server.api.files import router as files_router

        application.include_router(files_router)

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "lk-agent-runtime",
            "app_env": effective_settings.app_env,
            "llm_mock_mode": llm.mock_mode,
            "checkpoint_backend": effective_settings.checkpoint_backend,
            "tracing_enabled": obs_tracer.enabled,
            "tracing_backend": obs_tracer.effective_backend,
            "tracing_degraded": obs_tracer.degraded,
            "enabled_extensions": effective_settings.enabled_extensions_list,
            "loaded_extensions": (
                extension_manager.summary() if extension_manager is not None else []
            ),
            "active_locked_sessions": session_locks.active_sessions(),
        }

    return application


# 供 `uv run uvicorn server.app:app --reload` 直接加载的默认 ASGI 实例
app = create_app()
