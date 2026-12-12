"""
src/auth.py — Retailer Authentication, Session Signing & Google OAuth 2.0.

Provides:
- SQLite-backed `users` table (shared with data/audit_log.db)
- Scrypt password hashing + constant-time verification (stdlib, zero C-ext deps)
- HMAC-SHA256 signed HttpOnly session cookies
- Google OAuth 2.0 ("Continue with Google / Gmail") helpers
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "audit_log.db"
SESSION_COOKIE_NAME = "stockguard_session"
OAUTH_STATE_COOKIE = "stockguard_oauth_state"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


def _get_secret() -> bytes:
    secret = os.getenv("SESSION_SECRET", "stockguard-dev-secret-change-in-prod")
    return secret.encode("utf-8")


def _get_conn(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                store_name TEXT NOT NULL,
                password_hash TEXT,
                google_sub TEXT UNIQUE,
                auth_provider TEXT NOT NULL DEFAULT 'email',
                created_at TEXT NOT NULL
            )
        """)
    return conn


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return f"{base64.b64encode(salt).decode()}:{base64.b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_b64, dk_b64 = stored_hash.split(":", 1)
        salt = base64.b64decode(salt_b64)
        expected_dk = base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
        return hmac.compare_digest(dk, expected_dk)
    except Exception:
        return False


def create_session_token(user: dict[str, Any]) -> str:
    payload = {
        "uid": user["id"],
        "email": user["email"],
        "name": user["name"],
        "store_name": user["store_name"],
        "auth_provider": user.get("auth_provider", "email"),
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    sig = hmac.new(_get_secret(), raw.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_session_token(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        raw, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(_get_secret(), raw.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def register_user(
    email: str,
    password: str,
    name: str,
    store_name: str,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    conn = _get_conn(db_path)
    try:
        pw_hash = hash_password(password)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with conn:
            cur = conn.execute(
                """
                INSERT INTO users (email, name, store_name, password_hash, auth_provider, created_at)
                VALUES (?, ?, ?, ?, 'email', ?)
                """,
                (email_clean, name.strip() or email_clean.split("@")[0], store_name.strip() or "My Retail Store", pw_hash, now),
            )
            uid = cur.lastrowid
        return {
            "id": uid,
            "email": email_clean,
            "name": name.strip() or email_clean.split("@")[0],
            "store_name": store_name.strip() or "My Retail Store",
            "auth_provider": "email",
        }
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc
    finally:
        conn.close()


def authenticate_user(email: str, password: str, db_path: Path | str = DB_PATH) -> dict[str, Any] | None:
    email_clean = email.strip().lower()
    conn = _get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email_clean,)).fetchone()
        if not row or not row["password_hash"]:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "email": row["email"],
            "name": row["name"],
            "store_name": row["store_name"],
            "auth_provider": row["auth_provider"],
        }
    finally:
        conn.close()


def upsert_google_user(
    email: str,
    name: str,
    google_sub: str,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    email_clean = email.strip().lower()
    conn = _get_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE google_sub = ? OR email = ?",
            (google_sub, email_clean),
        ).fetchone()
        if row:
            with conn:
                conn.execute(
                    "UPDATE users SET google_sub = ?, name = ?, auth_provider = 'google' WHERE id = ?",
                    (google_sub, name or row["name"], row["id"]),
                )
            return {
                "id": row["id"],
                "email": row["email"],
                "name": name or row["name"],
                "store_name": row["store_name"],
                "auth_provider": "google",
            }
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        default_store = f"{(name or email_clean.split('@')[0]).split()[0]}'s Store"
        with conn:
            cur = conn.execute(
                """
                INSERT INTO users (email, name, store_name, google_sub, auth_provider, created_at)
                VALUES (?, ?, ?, ?, 'google', ?)
                """,
                (email_clean, name or email_clean.split("@")[0], default_store, google_sub, now),
            )
            uid = cur.lastrowid
        return {
            "id": uid,
            "email": email_clean,
            "name": name or email_clean.split("@")[0],
            "store_name": default_store,
            "auth_provider": "google",
        }
    finally:
        conn.close()


def get_current_user_optional(request: Request) -> dict[str, Any] | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token)


def require_user(request: Request) -> dict[str, Any]:
    user = get_current_user_optional(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user
