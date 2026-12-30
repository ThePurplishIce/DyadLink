"""Conversation and consent persistence across page refreshes.

Browser storage (localStorage) is unreliable here — tracking-prevention
settings block it. Instead a short token is kept in the page URL
(``?c=...``), which survives F5, and consent flags plus merged chat
messages live in a small JSON store on the app host keyed by that token.
"""

from __future__ import annotations

import time
import uuid

import streamlit as st

from . import rate_limit, session_store

_LOADED_KEY = "browser_history_loaded"
_STATE_KEY = "browser_history"
_CLEARED_KEY = "browser_history_cleared_ts"
_TOKEN_PARAM = "c"
_TOKEN_SESSION = "_dl_token"
_MAX_CONTENT_CHARS = 2000
_MAX_RESTORE_CHARS = 60000


def _token() -> str:
    token = st.session_state.get(_TOKEN_SESSION)
    if isinstance(token, str) and token:
        return token
    token = st.query_params.get(_TOKEN_PARAM)
    if isinstance(token, str) and token:
        st.session_state[_TOKEN_SESSION] = token
        return token
    return ""


def _ensure_token() -> str:
    token = _token()
    if not token:
        token = uuid.uuid4().hex[:16]
    st.session_state[_TOKEN_SESSION] = token
    st.query_params[_TOKEN_PARAM] = token
    return token


def current_token() -> str:
    """Public accessor for the visitor's persistence token."""
    return _token()


def ensure_token() -> str:
    """Public wrapper used by optional account binding."""
    return _ensure_token()


def adopt_token(token: str) -> None:
    """Make ``token`` the active URL/session token after account binding."""
    if not token:
        return
    st.session_state[_TOKEN_SESSION] = token
    st.query_params[_TOKEN_PARAM] = token


def reset_token_bound_state() -> None:
    """Drop per-token in-memory state before loading another token's data."""
    for key in (
        "chat_messages",
        "user_turns",
        "chat_completed",
        "input_error",
        "deepseek_usage_tokens",
        "asr_duration_ms",
        "tts_audio_cache",
        "tts_autoplay_pending",
        "call_pending_transcript",
        "call_transcript_confirmed",
        "call_reply",
        "active_api_mode",
        "mode_notice",
        "auto_memory_log",
        "informant_report",
        "informant_report_turn",
        _STATE_KEY,
        _LOADED_KEY,
        _CLEARED_KEY,
        "vision_captures",
        "vision_last_capture_id",
        "vision_error",
        "sensor_consent",
        "sensor_consent_toggle",
        "tts_autoplay",
        "tts_autoplay_toggle",
        "tts_slow",
        "tts_slow_toggle",
        "speech_language",
        "speech_language_option",
        "_language_restored",
        "a11y",
        "a11y_contrast_box",
        "profile_enabled",
        "profile_enabled_toggle",
        "emotion_enabled",
        "emotion_enabled_toggle",
        "family_share_enabled",
        "family_share_enabled_toggle",
        "family_account_share_enabled",
        "family_account_share_enabled_toggle",
        "personal_change_enabled",
        "personal_change_enabled_toggle",
        "personal_change_epoch",
        "personal_change_notice",
        "personal_change_feedback",
        "wellbeing_checkin_enabled",
        "wellbeing_checkin_enabled_toggle",
        "wellbeing_family_report_enabled",
        "wellbeing_family_report_enabled_toggle",
        "wellbeing_mood",
        "wellbeing_energy",
        "wellbeing_sleep",
        "wellbeing_cough",
        "wellbeing_delete_pending",
        "family_invite_code",
        "family_portal_redeem_code",
        "family_portal_notice",
        "emotion_demo_mode",
        "emotion_demo_mode_toggle",
        "profile_epoch",
        "emotion_epoch",
        "demo_epoch",
        "share_epoch",
        "profile_backfill_done",
        "pending_reply",
        "companion_active_turn_ids",
    ):
        st.session_state.pop(key, None)


def persist_token() -> None:
    """Re-apply the token query param; page navigation strips it."""
    token = st.session_state.get(_TOKEN_SESSION)
    if isinstance(token, str) and token and st.query_params.get(_TOKEN_PARAM) != token:
        st.query_params[_TOKEN_PARAM] = token


def _assign_message_ids() -> None:
    for message in st.session_state.get("chat_messages", []):
        if not message.get("mid"):
            message["mid"] = uuid.uuid4().hex[:12]
        if not message.get("ts"):
            message["ts"] = round(time.time(), 3)


def _serialize_messages() -> list[dict[str, object]]:
    cleared_ts = st.session_state.get(_CLEARED_KEY, 0)
    entries: list[dict[str, object]] = []
    for message in st.session_state.get("chat_messages", []):
        role = message.get("role")
        content = message.get("content")
        ts = message.get("ts") or 0
        if (
            role not in {"user", "assistant"}
            or not isinstance(content, str)
            or not content.strip()
            or ts < cleared_ts
            or message.get("ui_only")
        ):
            continue
        entry: dict[str, object] = {
            "mid": message.get("mid"),
            "ts": ts,
            "role": role,
            "content": content[:_MAX_CONTENT_CHARS],
            "mode": message.get("mode") or "",
            "blocked": bool(message.get("scope_blocked")),
            "ui_only": bool(message.get("ui_only")),
        }
        if isinstance(message.get("speech_cpm"), (int, float)):
            entry["speech_cpm"] = message["speech_cpm"]
        if isinstance(message.get("vocal"), dict):
            entry["vocal"] = message["vocal"]
        if isinstance(message.get("textual"), dict):
            entry["textual"] = message["textual"]
        entries.append(entry)
    return entries


def _restore_chat(entries: list[dict[str, object]]) -> None:
    if not entries or st.session_state.get("chat_messages"):
        return
    total = 0
    messages: list[dict[str, object]] = []
    user_turns = 0
    for entry in entries:
        content = entry["content"]
        if total + len(content) > _MAX_RESTORE_CHARS:
            break
        total += len(content)
        message: dict[str, object] = {
            "role": entry["role"],
            "content": content,
            "mid": entry["mid"],
            "ts": entry["ts"],
        }
        if entry.get("mode"):
            message["mode"] = entry["mode"]
        if isinstance(entry.get("speech_cpm"), (int, float)):
            message["speech_cpm"] = entry["speech_cpm"]
        if isinstance(entry.get("vocal"), dict):
            message["vocal"] = entry["vocal"]
        if isinstance(entry.get("textual"), dict):
            message["textual"] = entry["textual"]
        if entry.get("blocked"):
            message["scope_blocked"] = True
        if entry.get("ui_only"):
            message["ui_only"] = True
        elif entry["role"] == "user":
            user_turns += 1
        messages.append(message)
    st.session_state["chat_messages"] = messages
    st.session_state["user_turns"] = user_turns


def sync_browser_history() -> None:
    """Merge session messages into the token store; restore on first load."""
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("user_turns", 0)
    _assign_message_ids()

    token = _ensure_token()
    rate_limit.set_current_token(token)
    stored = session_store.get_messages(token)
    seen = {m.get("mid") for m in stored if isinstance(m, dict)}
    merged = list(stored)
    for entry in _serialize_messages():
        if entry["mid"] not in seen:
            merged.append(entry)
            seen.add(entry["mid"])
    session_store.save_messages(token, merged)
    st.session_state[_STATE_KEY] = merged

    if st.session_state.get(_LOADED_KEY):
        return
    st.session_state[_LOADED_KEY] = True
    if merged and not st.session_state["chat_messages"]:
        _restore_chat(merged)
        st.rerun()


def delete_browser_entry(mid: str) -> bool:
    """Delete one message everywhere: token store, history cache, live chat.

    Returns True when something was actually removed.
    """
    token = _token()
    if not token or not mid:
        return False
    stored = session_store.get_messages(token)
    filtered = [m for m in stored if isinstance(m, dict) and m.get("mid") != mid]
    if len(filtered) == len(stored):
        return False
    session_store.save_messages(token, filtered)
    st.session_state[_STATE_KEY] = filtered
    st.session_state["chat_messages"] = [
        m
        for m in st.session_state.get("chat_messages", [])
        if m.get("mid") != mid
    ]
    return True


def get_browser_history() -> list[dict[str, object]]:
    entries = st.session_state.get(_STATE_KEY)
    return entries if isinstance(entries, list) else []


def clear_browser_history() -> None:
    token = _token()
    from modules import auth

    account = auth.account_for_token(token)
    if account:
        auth.revoke_all_family_shares(account["username_key"])
    session_store.clear_observational_data(token)
    st.session_state[_STATE_KEY] = []
    st.session_state[_CLEARED_KEY] = time.time()
    st.session_state["chat_messages"] = []
    st.session_state["user_turns"] = 0
    st.session_state["chat_completed"] = False
    st.session_state["session_had_input"] = False
    st.session_state["crisis_events"] = []
    st.session_state.pop("crisis_flagged", None)
    st.session_state.pop("crisis_check_pending", None)
    for key in ("auto_memory_log", "informant_report", "informant_report_turn",
                "vision_captures", "vision_last_capture_id", "call_reply",
                "pending_reply", "call_last_utterance_ts", "call_last_spec_ts",
                "call_pending_transcript", "call_transcript_confirmed",
                "call_session_had_utterance", "call_capture_note_pending",
                "tts_audio_cache", "tts_autoplay_pending", "tts_manual_audio",
                "pending_speech_ms", "asr_duration_ms", "speech_samples",
                "voice_metrics", "pause_metrics", "vision_error"):
        st.session_state.pop(key, None)
    _reset_companion_session()


def _reset_companion_session() -> None:
    """Forget companion switches/epochs and invalidate in-flight results.

    Stored profile/emotion data is cleared separately through the session
    store so this helper stays safe for both history deletion and full erase.
    """
    for key in (
        "profile_enabled",
        "profile_enabled_toggle",
        "emotion_enabled",
        "emotion_enabled_toggle",
        "family_share_enabled",
        "family_share_enabled_toggle",
        "personal_change_enabled",
        "personal_change_enabled_toggle",
        "personal_change_notice",
        "personal_change_feedback",
        "wellbeing_checkin_enabled",
        "wellbeing_checkin_enabled_toggle",
        "wellbeing_family_report_enabled",
        "wellbeing_family_report_enabled_toggle",
        "wellbeing_mood",
        "wellbeing_energy",
        "wellbeing_sleep",
        "wellbeing_cough",
        "wellbeing_delete_pending",
        "emotion_demo_mode",
        "emotion_demo_mode_toggle",
        "profile_backfill_done",
        "pending_reply",
        "companion_active_turn_ids",
    ):
        st.session_state.pop(key, None)
    for epoch_key in (
        "profile_epoch",
        "emotion_epoch",
        "demo_epoch",
        "share_epoch",
        "personal_change_epoch",
    ):
        st.session_state[epoch_key] = uuid.uuid4().hex


def read_consent_state() -> str:
    return "1" if session_store.has_consent(_token()) else ""


def set_consent_storage() -> None:
    session_store.set_consent(_ensure_token())


def clear_all_storage() -> None:
    session_store.clear_token(_token())
    if _TOKEN_PARAM in st.query_params:
        del st.query_params[_TOKEN_PARAM]
    st.session_state.pop(_TOKEN_SESSION, None)
    st.session_state[_STATE_KEY] = []
    st.session_state[_CLEARED_KEY] = time.time()
    _reset_companion_session()
