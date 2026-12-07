"""统一身份认证装配工厂：支持 development 本地映射与 jwt 生产认证模式。"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import SecretStr

from agent_runtime.adapters.development_auth import (
    DevelopmentAuthenticator,
    LiveDevelopmentAuthenticator,
)
from agent_runtime.adapters.jwt_auth import JwtAuthenticator
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.runtime import Principal


class IdentityProvider(Protocol):
    def authenticate(self, authorization: str | None) -> Principal: ...
    def current(self, identity: Principal) -> Principal: ...


class AuthSettingsLike(Protocol):
    auth_mode: str
    environment: str
    identity_file: Path | None
    jwt_secret: SecretStr | None
    jwt_issuer: str | None
    jwt_audience: str | None


def build_authenticator(settings: AuthSettingsLike) -> tuple[IdentityProvider, str]:
    """根据 ServerSettings 构造认证器与用于 manifest 的非秘密身份源哈希。"""
    if settings.auth_mode == "development":
        if settings.identity_file is None:
            raise ValueError("development 认证模式必须配置 AGENT_RUNTIME_DEV_IDENTITY_FILE")
        live = LiveDevelopmentAuthenticator(settings.identity_file, settings.environment)
        DevelopmentAuthenticator(live.identities(), environment=settings.environment)
        ref = canonical_hash({"mode": "development-live@1", "path": str(settings.identity_file)})
        return live, ref
    if settings.auth_mode == "jwt":
        if settings.jwt_secret is None:
            raise ValueError("jwt 认证模式必须配置 AGENT_RUNTIME_JWT_SECRET")
        auth = JwtAuthenticator(
            settings.jwt_secret.get_secret_value(),
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
        )
        ref = canonical_hash(
            {
                "mode": "jwt-hs256@1",
                "issuer": settings.jwt_issuer or "",
                "audience": settings.jwt_audience or "",
            }
        )
        return auth, ref
    raise ValueError(
        f"不支持的认证模式 AGENT_RUNTIME_AUTH_MODE={settings.auth_mode}（仅支持 development / jwt）"
    )
