"""Cryptographically verified HMAC-SHA256 JWT authentication (no external deps)."""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Dict, Tuple


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


MIN_JWT_SECRET_LEN = 32


def get_jwt_secret() -> str:
    secret = os.getenv("APP_JWT_SECRET", "")
    if len(secret) < MIN_JWT_SECRET_LEN:
        raise RuntimeError(
            f"APP_JWT_SECRET must be set and at least {MIN_JWT_SECRET_LEN} characters long."
        )
    return secret


def create_jwt_token(user_id: str, role: str = "analyst", expires_in_sec: int = 3600, secret: str = "") -> str:
    key = (secret or get_jwt_secret()).encode("utf-8")
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps({"sub": user_id, "role": role, "exp": int(time.time()) + expires_in_sec}).encode("utf-8")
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
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise ValueError("Invalid JWT signature.")
    payload: Dict = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("JWT token has expired.")
    user_id = str(payload.get("sub") or "").strip()
    role = str(payload.get("role") or "viewer").strip()
    if not user_id:
        raise ValueError("JWT missing 'sub' claim.")
    return user_id, role

