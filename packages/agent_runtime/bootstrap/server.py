"""从工作区根目录的显式配置装配 API；不自动迁移或启动 Worker。"""

import os
from pathlib import Path

from dotenv import dotenv_values
from fastapi import FastAPI
from pydantic import Field, SecretStr

from agent_runtime.adapters.postgres.activation import PostgresReleaseActivation
from agent_runtime.bootstrap.api import create_app
from agent_runtime.bootstrap.observability import langfuse_sink
from agent_runtime.contracts.retention import RetentionPolicy
from agent_runtime.contracts.runtime import AdmissionProfile
from agent_runtime.contracts.specs import Contract


class ServerSettings(Contract):
    agent_profile: str = "assistant"
    agent_profiles: tuple[str, ...] = ("assistant",)
    rag_enabled: bool = False
    user_memory_enabled: bool = False
    database_dsn: SecretStr
    environment: str = "development"
    auth_mode: str = "development"
    identity_file: Path | None = None
    jwt_secret: SecretStr | None = None
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    admission: AdmissionProfile = Field(default_factory=AdmissionProfile)
    retention: RetentionPolicy = Field(default_factory=RetentionPolicy)
    activation_directory: Path | None = None
    plugin_modules: tuple[str, ...] = ()
    worker_max_concurrent_runs: int = Field(default=1, ge=1, le=64)


def load_server_settings(root: Path) -> ServerSettings:
    values = {
        key: value for key, value in dotenv_values(root / ".env").items() if value is not None
    }
    values.update(os.environ)
    dsn = values.get("AGENT_RUNTIME_DATABASE_DSN", "")
    auth_mode = values.get("AGENT_RUNTIME_AUTH_MODE", "development").strip() or "development"
    identity = values.get("AGENT_RUNTIME_DEV_IDENTITY_FILE", "")
    jwt_secret = values.get("AGENT_RUNTIME_JWT_SECRET", "")
    if not dsn:
        raise ValueError("请在工作区 .env 设置 AGENT_RUNTIME_DATABASE_DSN")
    if auth_mode == "development" and not identity:
        raise ValueError("development 模式请在工作区 .env 设置 AGENT_RUNTIME_DEV_IDENTITY_FILE")
    if auth_mode == "jwt" and not jwt_secret:
        raise ValueError("jwt 模式请在工作区 .env 设置 AGENT_RUNTIME_JWT_SECRET")
    profile = values.get("AGENT_RUNTIME_ADMISSION_PROFILE_FILE")
    admission = AdmissionProfile()
    if profile:
        admission = AdmissionProfile.model_validate_json(
            (root / profile).read_text(encoding="utf-8")
        )
    raw_profiles = values.get("AGENT_RUNTIME_AGENT_PROFILES", "").strip()
    if raw_profiles:
        profiles = tuple(dict.fromkeys(item.strip() for item in raw_profiles.split(",") if item.strip()))
    else:
        selected = values.get("AGENT_RUNTIME_AGENT_PROFILE", "assistant").strip() or "assistant"
        profiles = (selected,)
    if not profiles:
        profiles = ("assistant",)
    selected = profiles[0]
    retention = RetentionPolicy()
    retention_ref = values.get("AGENT_RUNTIME_RETENTION_PROFILE_FILE")
    activation_ref = values.get("AGENT_RUNTIME_ACTIVATION_DIRECTORY")
    if retention_ref:
        retention = RetentionPolicy.model_validate_json((root / retention_ref).read_text("utf-8"))
    for profile_name in profiles:
        if not (root / "config" / "agents" / f"{profile_name}.json").is_file():
            raise ValueError(f"未找到 Agent 配置: config/agents/{profile_name}.json")
    raw_plugins = values.get("AGENT_RUNTIME_PLUGIN_MODULES", "")
    plugins = tuple(item.strip() for item in raw_plugins.split(",") if item.strip())
    max_slots = int(values.get("AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS", "1"))
    return ServerSettings(
        agent_profile=selected,
        agent_profiles=profiles,
        rag_enabled=values.get("AGENT_RUNTIME_RAG_ENABLED", "false").lower() == "true",
        user_memory_enabled=(
            values.get("AGENT_RUNTIME_USER_MEMORY_ENABLED", "false").lower() == "true"
        ),
        database_dsn=SecretStr(dsn),
        environment=values.get("AGENT_RUNTIME_ENVIRONMENT", "development"),
        auth_mode=auth_mode,
        identity_file=(root / identity).resolve() if identity else None,
        jwt_secret=SecretStr(jwt_secret) if jwt_secret else None,
        jwt_issuer=values.get("AGENT_RUNTIME_JWT_ISSUER") or None,
        jwt_audience=values.get("AGENT_RUNTIME_JWT_AUDIENCE") or None,
        admission=admission,
        retention=retention,
        activation_directory=(root / activation_ref).resolve() if activation_ref else None,
        plugin_modules=plugins,
        worker_max_concurrent_runs=max_slots,
    )


def application() -> FastAPI:
    root = Path.cwd().resolve()
    from agent_runtime.bootstrap.assembly import build_api_assembly

    assembly = build_api_assembly(root)
    settings = assembly.settings
    auth = assembly.authenticator
    observations = langfuse_sink(root, settings.retention.external_trace_copies)
    if observations is not None:
        assembly.store.install_observation_sink(observations)
    activation = None
    if settings.activation_directory is not None:
        activation = PostgresReleaseActivation(
            assembly.store,
            settings.activation_directory,
            assembly.observe_execution_version,
            auth.current,
            user_memory_enabled=settings.user_memory_enabled,
        )
    return create_app(
        assembly.store,
        auth.authenticate,
        writes=assembly.store,
        reconcile=assembly.reconcile if assembly.has_writes else None,
        model_ready=lambda: assembly.model_ready,
        artifacts=assembly.artifacts,
        artifact_retention=assembly.artifact_retention,
        retention=assembly.retention,
        activate=activation.activate if activation else None,
        close_observations=observations.aclose if observations else None,
        user_memory=assembly.user_memory,
        require_optional_schema=assembly.require_optional_schema,
    )
