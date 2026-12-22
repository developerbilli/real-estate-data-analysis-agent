"""Cryptographically verified HMAC-SHA256 JWT authentication with strict claim validation."""

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from typing import Dict, Tuple

MIN_JWT_SECRET_LEN = 32
MAX_TOKEN_LIFETIME_SEC = 86400  # 24 hours
ALLOWED_JWT_ROLES = {"viewer", "analyst", "admin", "approver"}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def get_jwt_secret() -> str:
    secret = os.getenv("APP_JWT_SECRET", "")
    if len(secret) < MIN_JWT_SECRET_LEN:
        raise RuntimeError(
            f"APP_JWT_SECRET must be set and at least {MIN_JWT_SECRET_LEN} characters long."
        )
    return secret


def get_jwt_issuer() -> str:
    return os.getenv("APP_JWT_ISSUER", "real-estate-auth")


def get_jwt_audience() -> str:
    return os.getenv("APP_JWT_AUDIENCE", "real-estate-api")


def create_jwt_token(
    user_id: str,
    role: str = "analyst",
    expires_in_sec: int = 3600,
    secret: str = "",
) -> str:
    if role not in ALLOWED_JWT_ROLES:
        raise ValueError(f"Unsupported role '{role}'.")
    if expires_in_sec <= 0 or expires_in_sec > MAX_TOKEN_LIFETIME_SEC:
        raise ValueError(f"expires_in_sec must be between 1 and {MAX_TOKEN_LIFETIME_SEC}.")
    now = int(time.time())
    key = (secret or get_jwt_secret()).encode("utf-8")
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps({
            "sub": user_id,
            "role": role,
            "iss": get_jwt_issuer(),
            "aud": get_jwt_audience(),
            "jti": uuid.uuid4().hex,
            "iat": now,
            "exp": now + expires_in_sec,
        }).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def verify_jwt_token(token: str, secret: str = "") -> Tuple[str, str]:
    key = (secret or get_jwt_secret()).encode("utf-8")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT token.")
    header_b64, payload_b64, sig_b64 = parts

    header: Dict = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise ValueError("Invalid JWT signature.")

    payload: Dict = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    if payload.get("iss") != get_jwt_issuer():
        raise ValueError("Invalid JWT issuer.")
    if payload.get("aud") != get_jwt_audience():
        raise ValueError("Invalid JWT audience.")

    exp = payload.get("exp")
    iat = payload.get("iat")
    if not isinstance(exp, int) or not isinstance(iat, int):
        raise ValueError("JWT missing integer 'iat' or 'exp' claim.")
    now = int(time.time())
    if iat > now + 60:
        raise ValueError("JWT issued in the future.")
    if exp < now:
        raise ValueError("JWT token has expired.")
    if exp - iat > MAX_TOKEN_LIFETIME_SEC:
        raise ValueError("JWT token lifetime exceeds maximum allowed.")

    user_id = str(payload.get("sub") or "").strip()
    role = str(payload.get("role") or "").strip()
    if not user_id:
        raise ValueError("JWT missing 'sub' claim.")
    if role not in ALLOWED_JWT_ROLES:
        raise ValueError(f"Invalid JWT role '{role}'.")
    return user_id, role


def hash_password(password: str, salt: bytes = b"") -> str:
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters long.")
    use_salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), use_salt, 100_000)
    return f"{use_salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, dk_hex = stored_hash.split(":", 1)
        expected = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 100_000)
        return hmac.compare_digest(expected.hex(), dk_hex)
    except (ValueError, TypeError):
        return False
