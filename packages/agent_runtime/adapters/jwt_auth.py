"""标准 HS256 JWT 身份认证适配器；零外部依赖，严格校验签名、过期时间与服务端声明。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from agent_runtime.contracts.runtime import Principal, RuntimeFault


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def encode_hs256_jwt(payload: dict[str, Any], secret: str) -> str:
    """辅助函数：生成标准 HS256 JWT（供本地签发或集成测试使用）。"""
    header = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    body = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    signing_input = f"{header}.{body}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{body}.{_b64url_encode(signature)}"


class JwtAuthenticator:
    """生产可用的 HS256 JWT 认证器，满足服务端身份提取与权限映射契约。"""

    def __init__(
        self,
        secret: str,
        *,
        issuer: str | None = None,
        audience: str | None = None,
        leeway_seconds: int = 30,
    ) -> None:
        if len(secret) < 32:
            raise ValueError("AGENT_RUNTIME_JWT_SECRET 至少需要 32 个字符")
        self._secret = secret.encode("utf-8")
        self._issuer = issuer
        self._audience = audience
        self._leeway = max(0, leeway_seconds)

    def authenticate(self, authorization: str | None) -> Principal:
        if authorization is None or not authorization.startswith("Bearer "):
            raise RuntimeFault("UNAUTHENTICATED", 401)
        token = authorization[7:].strip()
        if not token or len(token) > 4096:
            raise RuntimeFault("UNAUTHENTICATED", 401)
        parts = token.split(".")
        if len(parts) != 3:
            raise RuntimeFault("UNAUTHENTICATED", 401)
        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            signature = _b64url_decode(sig_b64)
        except Exception:
            raise RuntimeFault("UNAUTHENTICATED", 401) from None
        if not isinstance(header, dict) or header.get("alg") != "HS256":
            raise RuntimeFault("UNAUTHENTICATED", 401)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected_sig):
            raise RuntimeFault("UNAUTHENTICATED", 401)
        if not isinstance(payload, dict):
            raise RuntimeFault("UNAUTHENTICATED", 401)
        now = time.time()
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or now > float(exp) + self._leeway:
            raise RuntimeFault("TOKEN_EXPIRED", 401)
        nbf = payload.get("nbf")
        if nbf is not None and (not isinstance(nbf, (int, float)) or now + self._leeway < float(nbf)):
            raise RuntimeFault("UNAUTHENTICATED", 401)
        if self._issuer is not None and payload.get("iss") != self._issuer:
            raise RuntimeFault("UNAUTHENTICATED", 401)
        if self._audience is not None:
            aud = payload.get("aud")
            matched = aud == self._audience or (isinstance(aud, list) and self._audience in aud)
            if not matched:
                raise RuntimeFault("UNAUTHENTICATED", 401)
        try:
            roles = payload.get("roles", ())
            scopes = payload.get("resource_scopes", ())
            return Principal.model_validate(
                {
                    "tenant_id": payload["tenant_id"],
                    "subject_id": payload["sub"],
                    "application_id": payload["app_id"],
                    "roles": frozenset(roles) if isinstance(roles, list) else roles,
                    "resource_scopes": frozenset(scopes) if isinstance(scopes, list) else scopes,
                }
            )
        except (KeyError, ValueError, TypeError):
            raise RuntimeFault("INVALID_TOKEN_CLAIMS", 401) from None

    def current(self, identity: Principal) -> Principal:
        """无状态 JWT 模式下保持已验签主体；如接入外部 IAM 撤权表可在此覆写。"""
        return identity
