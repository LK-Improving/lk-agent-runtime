"""HTTP 身份验证。签发方只为一个已核验的租户签发访问令牌。"""

from __future__ import annotations

import re
from pathlib import Path
from secrets import compare_digest
from typing import Literal, Protocol

import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config.settings import Settings


class AuthenticationError(Exception):
    """调用方统一返回 401，不回显原始凭证或验证细节。"""


class AuthenticatedIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    tenant_roles: tuple[Literal["guest", "user", "admin"], ...] = Field(min_length=1)

    @field_validator("user_id", "tenant_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.isprintable() or value != value.strip():
            raise ValueError("Invalid identity identifier")
        return value


class IdentityProvider(Protocol):
    async def authenticate(self, token: str) -> AuthenticatedIdentity: ...


class JWTIdentityProvider:
    def __init__(self, issuer: str, audience: str, public_key_path: str) -> None:
        if not all(s and s == s.strip() for s in (issuer, audience, public_key_path)):
            raise ValueError(
                "JWT 模式需要 AUTH_JWT_ISSUER、AUTH_JWT_AUDIENCE 和 AUTH_JWT_PUBLIC_KEY_PATH"
            )
        try:
            key = load_pem_public_key(Path(public_key_path).read_bytes())
        except (OSError, ValueError, UnsupportedAlgorithm) as exc:
            raise ValueError("无法读取 JWT 签发方的 PEM 公钥") from exc
        if not isinstance(key, RSAPublicKey) or key.key_size < 2048:
            raise ValueError("JWT 验签需要至少 2048 位的 RSA 公钥")
        self._key = key
        self._issuer = issuer
        self._audience = audience

    async def authenticate(self, token: str) -> AuthenticatedIdentity:
        try:
            claims = jwt.decode(
                token,
                self._key,
                algorithms=["RS256"],
                issuer=self._issuer,
                audience=self._audience,
                options={
                    "require": ["iss", "aud", "exp", "sub", "tenant_id", "tenant_roles"],
                    "strict_aud": True,
                },
            )
            for name in ("exp", "nbf", "iat"):
                if name in claims and type(claims[name]) is not int:
                    raise AuthenticationError
            # 通用 roles 和 platform_roles 均不参与运行时角色映射。
            return AuthenticatedIdentity(
                user_id=claims["sub"],
                tenant_id=claims["tenant_id"],
                tenant_roles=claims["tenant_roles"],
            )
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):
            raise AuthenticationError from None


class MockIdentityProvider:
    """单一服务端测试身份。凭证只验证访问权，不能选择用户或角色。"""

    def __init__(self, token: str) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", token):
            raise ValueError("本地 AUTH_MOCK_TOKEN 需要 32～128 个 URL 安全字符")
        self._token = token

    async def authenticate(self, token: str) -> AuthenticatedIdentity:
        if not token.isascii() or not compare_digest(token, self._token):
            raise AuthenticationError
        return AuthenticatedIdentity(
            user_id="local_guest", tenant_id="mock", tenant_roles=("guest",)
        )


def create_identity_provider(settings: Settings) -> IdentityProvider:
    if settings.server_allow_header_identity:
        raise ValueError("身份头已停用，请移除 SERVER_ALLOW_HEADER_IDENTITY 或设置为 false")
    if settings.auth_mode == "mock":
        if settings.app_env not in {"dev", "test"}:
            raise ValueError("AUTH_MODE=mock 仅允许在 dev/test 环境使用")
        return MockIdentityProvider(settings.auth_mock_token.get_secret_value())
    return JWTIdentityProvider(
        settings.auth_jwt_issuer,
        settings.auth_jwt_audience,
        settings.auth_jwt_public_key_path,
    )
