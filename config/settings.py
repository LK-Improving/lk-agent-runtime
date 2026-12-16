from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """全局运行配置（自动加载根目录 .env 与系统环境变量）。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM 配置 ---
    llm_api_key: str = Field(default="", description="OpenAI 兼容 API Key")
    llm_base_url: str = Field(default="https://api.openai.com/v1", description="OpenAI 兼容 Base URL")
    llm_model: str = Field(default="gpt-4o-mini", description="默认模型名称")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_mock_mode: bool = Field(
        default=False,
        description="开启后使用内置流式 Mock LLM，便于无 API Key 本地联调",
    )

    # --- 图引擎与默认身份配置 ---
    engine_max_steps: int = Field(default=8, ge=1, description="单轮最大执行步数，超限触发无工具兜底")
    engine_default_user_id: str = Field(default="local_guest")
    engine_default_roles: str = Field(default="guest", description="逗号分隔的默认角色列表（默认低权限）")

    # --- Checkpoint 状态持久化与数据库 ---
    checkpoint_backend: Literal["memory", "sqlite", "sqlalchemy"] = Field(
        default="sqlite",
        description="Checkpoint 存储后端（memory 适合单测，sqlite/sqlalchemy 支持持久化与 Alembic 迁移）",
    )
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/agent_checkpoints.db",
        description="异步 SQLAlchemy 数据库连接串（兼容 sqlite+aiosqlite 与 postgresql+asyncpg）",
    )

    # --- 零依赖可降级可观测性 / 追踪 ---
    tracing_enabled: bool = Field(
        default=False,
        description="false 时自动退化为本地结构化日志；true 时按 tracing_backend 上报或落盘",
    )
    tracing_backend: Literal["jsonl", "otel", "langfuse"] = Field(
        default="jsonl",
        description="启用追踪时的导出后端（若外部 SDK 缺失则自动降级为本地日志）",
    )
    tracing_log_file: str = Field(
        default="logs/traces.jsonl",
        description="tracing_backend=jsonl 时的本地 Trace 文件路径",
    )

    # --- FastAPI 服务层与同会话并发锁 ---
    server_host: str = Field(default="0.0.0.0")
    server_port: int = Field(default=8000, ge=1, le=65535)
    session_lock_wait_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="同会话并发锁等待秒数；0 表示快速失败直接返回 409 Conflict",
    )
    # 仅 HTTP 服务启动时检查认证配置，CLI 和迁移工具不依赖签发方。
    server_allow_header_identity: bool = False  # 仅用于检测并拒绝旧配置
    auth_mode: Literal["jwt", "mock"] = "jwt"
    auth_jwt_issuer: str = ""
    auth_jwt_audience: str = ""
    auth_jwt_public_key_path: str = ""
    auth_mock_token: SecretStr = SecretStr("")

    # --- 可插拔扩展动态开关 ---
    enabled_extensions: str = Field(default="", description="逗号分隔的启用扩展名")

    # --- 应用与提示词配置 ---
    app_env: str = Field(default="prod")
    log_level: str = Field(default="INFO")
    prompts_dir: str = Field(default="domain/prompts")

    @property
    def default_roles_list(self) -> list[str]:
        roles = [r.strip().lower() for r in self.engine_default_roles.split(",") if r.strip()]
        return roles or ["guest"]

    @property
    def enabled_extensions_list(self) -> list[str]:
        return [ext.strip().lower() for ext in self.enabled_extensions.split(",") if ext.strip()]

    @property
    def prompts_path(self) -> Path:
        raw = Path(self.prompts_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()

    @property
    def tracing_log_path(self) -> Path:
        raw = Path(self.tracing_log_file)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()

    @property
    def resolved_database_url(self) -> str:
        """统一规范化异步数据库连接串：自动解析相对 SQLite 路径并兼容标准 postgresql:// 与 sqlite:/// 前缀。"""
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return "postgresql+asyncpg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+asyncpg://" + url[len("postgresql://") :]
        if url.startswith("sqlite:///") and not url.startswith("sqlite+aiosqlite:///"):
            url = "sqlite+aiosqlite:///" + url[len("sqlite:///") :]

        prefix = "sqlite+aiosqlite:///./"
        if url.startswith(prefix):
            rel = url[len(prefix) :]
            abs_path = (PROJECT_ROOT / rel).resolve().as_posix()
            return f"sqlite+aiosqlite:///{abs_path}"
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
