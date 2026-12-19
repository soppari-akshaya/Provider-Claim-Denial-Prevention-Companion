"""Stateless HMAC-signed session token authentication and role guards."""

import base64
import hashlib
import hmac
import json
import time

from fastapi import Depends, HTTPException, Request

from .config import AUTH_COOKIE_NAME, AUTH_SECRET, AUTH_TOKEN_TTL_SECONDS
from . import db


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def create_access_token(user: dict, remember: bool = False) -> str:
    """Create a signed HMAC-SHA256 token bound to the authenticated user's ID."""
    now = int(time.time())
    ttl = AUTH_TOKEN_TTL_SECONDS if remember else min(AUTH_TOKEN_TTL_SECONDS, 86400)
    payload = {
        "sub": int(user["id"]),
        "email": str(user["email"]),
        "role": str(user.get("role") or "provider"),
        "iat": now,
        "exp": now + ttl,
    }
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_access_token(token: str) -> dict | None:
    """Verify token signature and expiration; return decoded payload or None."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            AUTH_SECRET.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        provided_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if not payload.get("sub"):
            return None
        return payload
    except Exception:
        return None


def extract_token(request: Request) -> str | None:
    """Extract bearer token from Authorization header or HttpOnly session cookie."""
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    cookie_token = (request.cookies.get(AUTH_COOKIE_NAME) or "").strip()
    return cookie_token or None


def get_optional_user(request: Request) -> dict | None:
    """Return the authenticated user record if a valid token/cookie is present, else None."""
    token = extract_token(request)
    if not token:
        return None
    payload = verify_access_token(token)
    if not payload:
        return None
    try:
        user = db.get_user_by_id(int(payload["sub"]))
    except db.DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not user or not user.get("is_active", 1):
        return None
    return {
        "id": int(user["id"]),
        "full_name": user["full_name"],
        "email": user["email"],
        "role": user.get("role") or "provider",
    }


def get_current_user(request: Request) -> dict:
    """Require an authenticated user; never trust client-supplied user_id."""
    user = get_optional_user(request)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in.",
        )
    return user


def require_admin(current_user: dict = Depends(get_current_user)) -> dict:
    """Restrict access to users with the admin role."""
    if str(current_user.get("role") or "").strip().lower() != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator privileges required.",
        )
    return current_user
