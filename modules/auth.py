"""Optional local accounts and token binding.

The app remains usable without an account. Signing in binds the anonymous
``?c=`` session token to the account so its records can be restored. Owners
may separately issue a short-lived, one-use family invitation; it grants
read-only access only to a coarse seven-day self-report summary, never to
chat or raw media.

Security notes:

* Passwords are never stored. Each account uses a random salt and
  PBKDF2-HMAC-SHA256.
* This is a lightweight hackathon-grade account system, not an identity
  provider: no email/phone verification and no password reset flow.
* The underlying deployment storage is the same temporary SQLite storage
  used for session records, so operators should still treat it as
  prototype infrastructure rather than a long-term user database.
"""

from __future__ import annotations

from html import escape
import hashlib
import hmac
import os
import secrets
import sqlite3
import tempfile
import time
import unicodedata
import uuid
from html import escape
from pathlib import Path

import streamlit as st

from modules import session_store
from modules.browser_history import (
    adopt_token,
    current_token,
    ensure_token,
    reset_token_bound_state,
)
from modules.i18n import tr

_AUTH_PATH = Path(
    os.environ.get("DYADLINK_AUTH_DB", Path(tempfile.gettempdir()) / "dyadlink_auth.sqlite3")
)
_PBKDF2_ITERATIONS = 260_000
_MIN_PASSWORD_CHARS = 8
_LOGIN_WINDOW_SECONDS = 5 * 60.0
_MAX_LOGIN_ATTEMPTS = 5
_FAMILY_INVITE_TTL_SECONDS = 15 * 60.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username_key TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    iterations INTEGER NOT NULL,
    primary_token TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS token_bindings (
    token TEXT PRIMARY KEY,
    username_key TEXT NOT NULL,
    bound_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS login_attempts (
    username_key TEXT PRIMARY KEY,
    window_started_at REAL NOT NULL,
    attempts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS family_invites (
    code_hash TEXT PRIMARY KEY,
    owner_username_key TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS family_shares (
    owner_username_key TEXT NOT NULL,
    viewer_username_key TEXT NOT NULL,
    created_at REAL NOT NULL,
    revoked_at REAL,
    PRIMARY KEY (owner_username_key, viewer_username_key)
);
"""


class AuthError(Exception):
    """User-correctable authentication failure with an i18n error code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _connect() -> sqlite3.Connection:
    _AUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_AUTH_PATH), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(_SCHEMA)
    return conn


def normalize_username(username: str) -> str:
    return unicodedata.normalize("NFKC", username or "").strip().casefold()


def _validate_username(username: str) -> str:
    display = unicodedata.normalize("NFKC", username or "").strip()
    key = normalize_username(username)
    if not 3 <= len(key) <= 64 or any(ch.isspace() for ch in key):
        raise AuthError("auth_error_username")
    if not all(ch.isalnum() or ch in "@._+-" for ch in key):
        raise AuthError("auth_error_username")
    return display


def _hash_password(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations
    )


def _row_to_account(row) -> dict | None:
    if not row:
        return None
    return {
        "username_key": row[0],
        "display_name": row[1],
        "primary_token": row[4],
        "created_at": row[5],
    }


def get_account(username: str) -> dict | None:
    key = normalize_username(username)
    if not key:
        return None
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT username_key, display_name, password_hash, salt,"
            " primary_token, created_at FROM users WHERE username_key = ?",
            (key,),
        ).fetchone()
        return _row_to_account(row)
    finally:
        conn.close()


def create_account(username: str, password: str) -> dict:
    display = _validate_username(username)
    key = normalize_username(username)
    if len(password or "") < _MIN_PASSWORD_CHARS:
        raise AuthError("auth_error_weak")
    salt = secrets.token_bytes(16)
    digest = _hash_password(password, salt, _PBKDF2_ITERATIONS)
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "INSERT INTO users (username_key, display_name, password_hash,"
                " salt, iterations, primary_token, created_at)"
                " VALUES (?, ?, ?, ?, ?, NULL, ?)",
                (
                    key,
                    display,
                    digest.hex(),
                    salt.hex(),
                    _PBKDF2_ITERATIONS,
                    time.time(),
                ),
            )
    except sqlite3.IntegrityError as error:
        raise AuthError("auth_error_exists") from error
    finally:
        conn.close()
    return {"username_key": key, "display_name": display, "primary_token": None}


def _register_login_attempt(conn: sqlite3.Connection, username_key: str) -> None:
    """Count one login attempt inside the caller's transaction.

    The limit is enforced in the account database rather than only in the UI,
    so direct calls to ``verify_account`` receive the same protection. The
    fixed window intentionally does not extend while further attempts arrive.
    """
    now = time.time()
    conn.execute(
        "DELETE FROM login_attempts WHERE window_started_at < ?",
        (now - _LOGIN_WINDOW_SECONDS,),
    )
    row = conn.execute(
        "SELECT window_started_at, attempts FROM login_attempts"
        " WHERE username_key = ?",
        (username_key,),
    ).fetchone()
    if row and now - float(row[0]) < _LOGIN_WINDOW_SECONDS:
        if int(row[1]) >= _MAX_LOGIN_ATTEMPTS:
            raise AuthError("auth_error_rate_limited")
        started_at = float(row[0])
        attempts = int(row[1]) + 1
    else:
        started_at = now
        attempts = 1
    conn.execute(
        "INSERT OR REPLACE INTO login_attempts"
        " (username_key, window_started_at, attempts) VALUES (?, ?, ?)",
        (username_key, started_at, attempts),
    )


def verify_account(username: str, password: str) -> dict | None:
    key = normalize_username(username)
    if not key or not password:
        return None
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT username_key, display_name, password_hash, salt,"
            " iterations, primary_token, created_at FROM users"
            " WHERE username_key = ?",
            (key,),
        ).fetchone()
        if row:
            _register_login_attempt(conn, key)
            expected = bytes.fromhex(row[2])
            salt = bytes.fromhex(row[3])
            iterations = int(row[4])
        else:
            expected = b"\x00" * 32
            salt = b"\x00" * 16
            iterations = _PBKDF2_ITERATIONS
        actual = _hash_password(password, salt, iterations)
        if not row or not hmac.compare_digest(actual, expected):
            conn.commit()
            return None
        conn.execute(
            "DELETE FROM login_attempts WHERE username_key = ?",
            (key,),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return {
        "username_key": row[0],
        "display_name": row[1],
        "primary_token": row[5],
        "created_at": row[6],
    }


def account_for_token(token: str) -> dict | None:
    if not token:
        return None
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT u.username_key, u.display_name, u.primary_token, u.created_at"
            " FROM token_bindings b JOIN users u ON u.username_key = b.username_key"
            " WHERE b.token = ?",
            (token,),
        ).fetchone()
        if not row:
            return None
        return {
            "username_key": row[0],
            "display_name": row[1],
            "primary_token": row[2],
            "created_at": row[3],
        }
    finally:
        conn.close()


def _set_primary_token(username_key: str, token: str) -> None:
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "UPDATE users SET primary_token = ? WHERE username_key = ?",
                (token, username_key),
            )
    finally:
        conn.close()


def _claim_primary_token(username_key: str, candidate: str) -> str:
    """Claim ``candidate`` as canonical unless another device already did.

    Login can happen concurrently on two devices. The compare-and-set style
    transaction ensures they converge on one canonical token instead of each
    keeping a separate fragment of the same account's history.
    """
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT primary_token FROM users WHERE username_key = ?",
            (username_key,),
        ).fetchone()
        primary = row[0] if row and row[0] else ""
        if not primary:
            conn.execute(
                "UPDATE users SET primary_token = ? WHERE username_key = ?",
                (candidate, username_key),
            )
            primary = candidate
        conn.commit()
        return primary
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def bind_token(username_key: str, token: str) -> None:
    if not username_key or not token:
        return
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO token_bindings (token, username_key, bound_at)"
                " VALUES (?, ?, ?)",
                (token, username_key, time.time()),
            )
    finally:
        conn.close()


def bind_account_to_current_token(account: dict) -> dict:
    """Bind/merge the active anonymous token and return what happened.

    If the active token is already bound to a *different* account, it is
    never merged — that would leak one account's observations into another.
    In that unusual shared-device case the destination account simply gets
    a fresh canonical token.
    """
    source_token = ensure_token()
    username_key = account["username_key"]
    primary = account.get("primary_token") or ""
    existing = account_for_token(source_token)
    cross_account = bool(existing and existing["username_key"] != username_key)

    if not primary:
        # Never claim another account's token as this account's canonical
        # token. A fresh token is safer than merging or stealing history.
        candidate = uuid.uuid4().hex[:16] if cross_account else source_token
        primary = _claim_primary_token(username_key, candidate)
        account["primary_token"] = primary

    merged = False
    if source_token != primary and not cross_account:
        merged = session_store.merge_records(source_token, primary)

    if not cross_account:
        bind_token(username_key, source_token)
    bind_token(username_key, primary)
    session_store.mark_account_bound(primary)
    switched = source_token != primary
    if switched or merged:
        adopt_token(primary)
    return {
        "primary_token": primary,
        "source_token": source_token,
        "merged": merged,
        "switched": switched,
        "cross_account_blocked": cross_account,
    }


def sync_auth_token() -> dict | None:
    """Resolve an old/bound token alias to the account's canonical token."""
    token = current_token()
    if not token:
        return None
    account = account_for_token(token)
    if not account:
        return None
    primary = account.get("primary_token") or ""
    if not primary:
        primary = _claim_primary_token(account["username_key"], token)
        account["primary_token"] = primary
    if token != primary:
        # A secondary token can occasionally accumulate data if it was used
        # before binding completed. Move it once, then continue from primary.
        session_store.merge_records(token, primary)
        adopt_token(primary)
        reset_token_bound_state()
        st.rerun()
    return account


def current_account() -> dict | None:
    return account_for_token(current_token())


def create_family_invite(owner_username_key: str) -> str | None:
    """Create a one-use, short-lived invite for a weekly self-report summary."""
    owner_key = normalize_username(owner_username_key)
    owner = get_account(owner_key)
    owner_token = owner.get("primary_token") if owner else None
    if not owner_key or not owner_token:
        return None
    settings = session_store.get_settings(owner_token)
    if not (
        settings.get("family_account_share_enabled") is True
        and settings.get("wellbeing_checkin_enabled") is True
    ):
        return None

    code = secrets.token_urlsafe(24)
    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
    now = time.time()
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "DELETE FROM family_invites WHERE expires_at <= ?",
                (now,),
            )
            conn.execute(
                "INSERT INTO family_invites "
                "(code_hash, owner_username_key, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    code_hash,
                    owner_key,
                    now,
                    now + _FAMILY_INVITE_TTL_SECONDS,
                ),
            )
    finally:
        conn.close()
    return code


def redeem_family_invite(
    viewer_username_key: str, code: str
) -> dict | None:
    """Redeem a one-use invite without exposing the owner's record token."""
    viewer_key = normalize_username(viewer_username_key)
    candidate = (code or "").strip()
    if not viewer_key or not candidate or len(candidate) > 128:
        return None
    code_hash = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT u.username_key, u.display_name, u.primary_token, i.expires_at "
            "FROM family_invites i JOIN users u "
            "ON u.username_key = i.owner_username_key "
            "WHERE i.code_hash = ?",
            (code_hash,),
        ).fetchone()
        if not row or float(row[3]) <= time.time() or row[0] == viewer_key:
            conn.rollback()
            return None
        viewer = conn.execute(
            "SELECT 1 FROM users WHERE username_key = ?",
            (viewer_key,),
        ).fetchone()
        if not viewer or not row[2]:
            conn.rollback()
            return None
        settings = session_store.get_settings(row[2])
        if not (
            settings.get("family_account_share_enabled") is True
            and settings.get("wellbeing_checkin_enabled") is True
        ):
            conn.execute(
                "DELETE FROM family_invites WHERE code_hash = ?",
                (code_hash,),
            )
            conn.commit()
            return None
        now = time.time()
        conn.execute(
            "INSERT INTO family_shares "
            "(owner_username_key, viewer_username_key, created_at, revoked_at) "
            "VALUES (?, ?, ?, NULL) "
            "ON CONFLICT(owner_username_key, viewer_username_key) DO UPDATE SET "
            "created_at = excluded.created_at, revoked_at = NULL",
            (row[0], viewer_key, now),
        )
        conn.execute(
            "DELETE FROM family_invites WHERE code_hash = ?",
            (code_hash,),
        )
        conn.commit()
        return {
            "username_key": row[0],
            "display_name": row[1],
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def family_share_viewers(owner_username_key: str) -> list[dict]:
    owner_key = normalize_username(owner_username_key)
    if not owner_key:
        return []
    owner = get_account(owner_key)
    if not owner or not owner.get("primary_token"):
        return []
    owner_settings = session_store.get_settings(owner["primary_token"])
    if not (
        owner_settings.get("family_account_share_enabled") is True
        and owner_settings.get("wellbeing_checkin_enabled") is True
    ):
        revoke_all_family_shares(owner_key)
        return []
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT u.username_key, u.display_name, s.created_at "
            "FROM family_shares s JOIN users u "
            "ON u.username_key = s.viewer_username_key "
            "WHERE s.owner_username_key = ? AND s.revoked_at IS NULL "
            "ORDER BY s.created_at DESC",
            (owner_key,),
        ).fetchall()
        return [
            {
                "username_key": row[0],
                "display_name": row[1],
                "created_at": row[2],
            }
            for row in rows
        ]
    finally:
        conn.close()


def family_shared_owners(viewer_username_key: str) -> list[dict]:
    viewer_key = normalize_username(viewer_username_key)
    if not viewer_key:
        return []
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT u.username_key, u.display_name, u.primary_token, s.created_at "
            "FROM family_shares s JOIN users u "
            "ON u.username_key = s.owner_username_key "
            "WHERE s.viewer_username_key = ? AND s.revoked_at IS NULL "
            "ORDER BY s.created_at DESC",
            (viewer_key,),
        ).fetchall()
    finally:
        conn.close()
    result = []
    for row in rows:
        settings = session_store.get_settings(row[2] or "")
        if (
            settings.get("family_account_share_enabled") is True
            and settings.get("wellbeing_checkin_enabled") is True
        ):
            result.append(
                {
                    "username_key": row[0],
                    "display_name": row[1],
                    "created_at": row[3],
                }
            )
    return result


def shared_family_summary(
    viewer_username_key: str, owner_username_key: str
) -> dict | None:
    viewer_key = normalize_username(viewer_username_key)
    owner_key = normalize_username(owner_username_key)
    if not viewer_key or not owner_key:
        return None
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT u.display_name, u.primary_token "
            "FROM family_shares s JOIN users u "
            "ON u.username_key = s.owner_username_key "
            "WHERE s.owner_username_key = ? "
            "AND s.viewer_username_key = ? AND s.revoked_at IS NULL",
            (owner_key, viewer_key),
        ).fetchone()
    finally:
        conn.close()
    if not row or not row[1]:
        return None
    settings = session_store.get_settings(row[1])
    if not (
        settings.get("family_account_share_enabled") is True
        and settings.get("wellbeing_checkin_enabled") is True
    ):
        return None
    from modules import wellbeing

    checkins = session_store.get_extra(row[1], wellbeing.STORAGE_KEY)
    summary = wellbeing.weekly_summary(
        checkins if isinstance(checkins, list) else []
    )
    return {
        "display_name": row[0],
        "summary": summary,
    }


def revoke_family_share(owner_username_key: str, viewer_username_key: str) -> None:
    owner_key = normalize_username(owner_username_key)
    viewer_key = normalize_username(viewer_username_key)
    if not owner_key or not viewer_key:
        return
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "UPDATE family_shares SET revoked_at = ? "
                "WHERE owner_username_key = ? AND viewer_username_key = ? "
                "AND revoked_at IS NULL",
                (time.time(), owner_key, viewer_key),
            )
    finally:
        conn.close()


def revoke_all_family_shares(owner_username_key: str) -> None:
    owner_key = normalize_username(owner_username_key)
    if not owner_key:
        return
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "UPDATE family_shares SET revoked_at = ? "
                "WHERE owner_username_key = ? AND revoked_at IS NULL",
                (time.time(), owner_key),
            )
            conn.execute(
                "DELETE FROM family_invites WHERE owner_username_key = ?",
                (owner_key,),
            )
    finally:
        conn.close()


def logout_to_fresh_token() -> None:
    """Leave the account context by starting a fresh anonymous token.

    Existing token links remain credentials for the data they already exposed
    (as before accounts existed); logout therefore means "this browser now
    starts a new anonymous session", not cryptographic revocation.
    """
    adopt_token(uuid.uuid4().hex[:16])
    reset_token_bound_state()


def render_auth_controls() -> None:
    """Sidebar optional login/register UI."""
    if not st.session_state.get("external_processing_consent_v4"):
        return
    account = current_account()
    with st.sidebar:
        st.markdown(
            f'<div class="sidebar-section-label">{escape(tr("auth_title"))}</div>',
            unsafe_allow_html=True,
        )
        if account:
            notice = st.session_state.pop("auth_notice", None)
            if notice:
                st.success(notice)
            st.success(tr("auth_logged_in_as", name=account["display_name"]))
            st.caption(tr("auth_restore_note"))
            if st.button(
                tr("auth_logout"),
                key="auth_logout_button",
                help=tr("auth_logout_help"),
                width="stretch",
            ):
                logout_to_fresh_token()
                st.session_state["auth_notice"] = tr("auth_logged_out")
                st.rerun()
            return

        notice = st.session_state.pop("auth_notice", None)
        if notice:
            st.info(notice)
        render_login_register_form()


def render_login_register_form(key_suffix: str = "") -> None:
    # ``key_suffix`` namespaces widget keys so the same form can also render
    # inline on pages that need an account (e.g. the family portal).
    mode = st.radio(
        tr("auth_mode"),
        [tr("auth_login"), tr("auth_register")],
        horizontal=True,
        key=f"auth_mode_radio{key_suffix}",
        label_visibility="collapsed",
    )
    is_register = mode == tr("auth_register")
    with st.form(f"auth_sidebar_form{key_suffix}", clear_on_submit=False):
        username = st.text_input(
            tr("auth_username"), key=f"auth_username_input{key_suffix}"
        )
        password = st.text_input(
            tr("auth_password"),
            key=f"auth_password_input{key_suffix}",
            type="password",
            help=tr("auth_password_help"),
        )
        submitted = st.form_submit_button(
            tr("auth_submit_register" if is_register else "auth_submit_login"),
            type="primary",
            width="stretch",
        )
    if not submitted:
        return
    if not username.strip() or not password:
        st.error(tr("auth_error_required"))
        return
    try:
        if is_register:
            account = create_account(username, password)
        else:
            account = verify_account(username, password)
            if not account:
                st.error(tr("auth_error_invalid"))
                return
    except AuthError as error:
        st.error(tr(error.code))
        return

    result = bind_account_to_current_token(account)
    if result.get("switched") or result.get("merged"):
        reset_token_bound_state()
    st.session_state["auth_notice"] = tr(
        "auth_success_register" if is_register else "auth_success_login"
    )
    if result.get("merged"):
        st.session_state["auth_notice"] += " " + tr("auth_merged")
    if result.get("cross_account_blocked"):
        st.session_state["auth_notice"] += " " + tr("auth_cross_blocked")
    st.rerun()
