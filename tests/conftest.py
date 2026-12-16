from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from config.settings import Settings


@pytest.fixture(scope="session")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def jwt_settings(tmp_path: Path, signing_key: rsa.RSAPrivateKey) -> Settings:
    path = tmp_path / "issuer.pem"
    path.write_bytes(
        signing_key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    )
    return Settings(
        _env_file=None,
        app_env="prod",
        auth_mode="jwt",
        auth_jwt_issuer="https://issuer.test",
        auth_jwt_audience="runtime-test",
        auth_jwt_public_key_path=str(path),
        server_allow_header_identity=False,
        llm_mock_mode=True,
        tracing_enabled=False,
        checkpoint_backend="memory",
        enabled_extensions="",
    )


@pytest.fixture
def sign_token(signing_key: rsa.RSAPrivateKey) -> Callable[..., str]:
    def sign(*, omit: str | None = None, **changes: Any) -> str:
        claims = {
            "iss": "https://issuer.test",
            "aud": "runtime-test",
            "exp": int(time.time()) + 300,
            "sub": "alice",
            "tenant_id": "tenant-a",
            "tenant_roles": ["user"],
            **changes,
        }
        if omit:
            del claims[omit]
        return jwt.encode(claims, signing_key, algorithm="RS256")

    return sign
