"""
Authentication & Authorization module for DocPlus.

Implements:
- `bcrypt` password hashing with automatic per-user salt.
- `PyJWT` HS256 signed session tokens using `JWT_SECRET` from env.
- Dual token transport: `Authorization: Bearer <token>` header AND
  `HttpOnly; SameSite=Lax` cookie (`docplus_token`) so `<iframe src=".../file#page=X">`
  and Markdown download links authenticate seamlessly in browsers.
"""

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt
import jwt
from fastapi import HTTPException, Request, Response, status

from backend.config import settings
from backend.database import get_user_by_id

SESSION_COOKIE_NAME = "docplus_token"
JWT_ALGORITHM = "HS256"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 255 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address.")
    return cleaned


def validate_password(password: str) -> str:
    pw = password or ""
    if len(pw) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if len(pw.encode("utf-8")) > 72:
        raise ValueError("Password must not exceed 72 UTF-8 bytes.")
    return pw


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Constant-time bcrypt password verification."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def create_access_token(user: Dict[str, Any]) -> str:
    """Issue a signed HS256 JWT token for an authenticated user."""
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=settings.jwt_expire_hours)
    payload = {
        "sub": str(user["id"]),
        "email": user["email"],
        "name": user["full_name"],
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
    }
    return jwt.encode(payload, settings.get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate an HS256 JWT token."""
    try:
        return jwt.decode(
            token,
            settings.get_jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired. Please sign in again.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token. Please sign in again.",
        ) from exc


def set_session_cookie(response: Response, token: str) -> None:
    """Attach the signed session token as an HttpOnly SameSite=Lax cookie."""
    max_age = settings.jwt_expire_hours * 3600
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def extract_token_from_request(request: Request) -> Optional[str]:
    """Extract JWT from Bearer Authorization header first, falling back to HttpOnly cookie."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    return None


def get_current_user(request: Request) -> Dict[str, Any]:
    """FastAPI dependency returning the authenticated user or raising HTTP 401."""
    token = extract_token_from_request(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to continue.",
        )
    claims = decode_access_token(token)
    user = get_user_by_id(str(claims["sub"]))
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found. Please sign in again.",
        )
    return user
