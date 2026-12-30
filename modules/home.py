from __future__ import annotations

import base64
import contextvars
from datetime import date
from html import escape
from pathlib import Path
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
import streamlit.components.v1 as components
from streamlit.errors import StreamlitInvalidLayoutContextError

from modules import baseline
from modules.audio_features import analyze_wav
from modules.browser_history import current_token, sync_browser_history
from modules import emotion_assessment
from modules.emotion_feed import render_emotion_feed
from modules import personal_change
from modules import preferences
from modules.preferences_ui import render_preferences_panel
from modules.consent import CONSENT_SESSION_KEY
from modules.deepseek_service import (
    DeepSeekBudgetExceeded,
    DeepSeekServiceError,
    TranscriptionResult,
    generate_greeting,
    generate_informant_summary,
    generate_reply,
    generate_reply_stream,
    get_api_key,
    transcribe_audio,
)
from modules.emotion import is_emotionally_distressed
from modules.i18n import (
    get_response_language,
    get_speech_language,
    get_ui_language,
    get_tts_voice,
    localize_service_error,
    tr,
)
from modules import session_store
from modules.crisis import (
    classify_crisis_with_model,
    confirms_crisis_check,
    crisis_event,
    detects_ambiguous_crisis,
    detects_crisis,
    detects_gas_hazard,
)
from modules.pii_guard import detect_pii
from modules.medical_safety import detects_emergency_symptom, requires_medical_disclaimer
from modules.memory_extractor import (
    extract_memory_from_input,
    extract_memory_with_key,
)
from modules.observation_log import (
    initialize_observation_state,
    render_observation_panel,
    reset_observation_state,
    sensor_context_text,
)
from modules.scope_guard import contains_disallowed_content, is_out_of_scope_request
from modules.text_features import TRACKED_FEATURES, analyze_text
from modules.ui import render_brand
from modules.vision_component import mount_vision_observer
from modules.vision_session import record_result, sync_captures
from modules.tts_service import TTSError, autoplay_audio_html, synthesize_speech
from modules.voice_turn import (
    drop_turn,
    get_turn,
    register_turn,
    run_voice_turn,
    start_background,
)


# ---------------------------------------------------------------------------
# Speculative ASR cache — inlined here (not in voice_turn) on purpose:
# Streamlit Cloud deploys pull in-place into a long-running process whose
# sys.modules can hold a STALE copy of any module imported before the pull.
# home.py is re-executed per session, so keeping the cache here guarantees
# the implementation always matches the call sites in this file — version
# skew cannot break the app.
#
# The browser uploads the utterance clip when silence crosses 500ms — before
# the 1000ms turn-end cutoff — because trailing silence is trimmed either
# way and the content cannot change anymore. Transcription overlaps the
# remaining silence window instead of starting after it. Entries expire
# fast; a clip whose speech resumes simply never gets claimed.
# ---------------------------------------------------------------------------

_SPEC_LOCK = threading.Lock()
_SPEC_CACHE: "dict[str, dict]" = {}
_SPEC_TTL_SECONDS = 60.0


def start_speculative_asr(key: str, audio_bytes: bytes, transcribe) -> None:
    """Begin transcribing a speculative clip on the voice pool.

    ``transcribe`` is a zero-arg callable performing the ASR (closure over
    the api key); its Future is stored alongside the raw bytes so a failed
    speculation can be retried synchronously when claimed.
    """
    future = start_background(transcribe)
    now = time.time()
    with _SPEC_LOCK:
        for stale in [k for k, v in _SPEC_CACHE.items() if now - v["at"] > _SPEC_TTL_SECONDS]:
            _SPEC_CACHE.pop(stale, None)
        _SPEC_CACHE[key] = {"future": future, "audio": audio_bytes, "at": now}


def claim_speculative_asr(key: str) -> "dict | None":
    """Pop a speculative entry (one-shot) for the final utterance."""
    with _SPEC_LOCK:
        return _SPEC_CACHE.pop(key, None)


MOCK_QUESTION_KEYS = (
    "mock_q1",
    "mock_q2",
    "mock_q3",
    "mock_q4",
)
SUMMARY_BUTTON_AFTER_TURNS = 4
INFORMANT_REPORT_INTERVAL = 5

def _initialize_state() -> None:
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("user_turns", 0)
    st.session_state["chat_completed"] = False
    st.session_state.setdefault("pending_speech_ms", None)
    st.session_state.setdefault("empathy_turns_left", 0)
    st.session_state.setdefault("input_error", None)
    st.session_state.setdefault("deepseek_usage_tokens", 0)
    st.session_state.setdefault("asr_duration_ms", 0)
    st.session_state.setdefault("tts_autoplay_pending", None)
    st.session_state.setdefault("informant_report", None)
    if not isinstance(st.session_state.get("crisis_events"), list):
        saved_crisis_events = session_store.get_extra(current_token(), "crisis_events")
        st.session_state["crisis_events"] = (
            saved_crisis_events if isinstance(saved_crisis_events, list) else []
        )
    if st.session_state["crisis_events"]:
        st.session_state["crisis_flagged"] = True
    if st.session_state["informant_report"] is None:
        saved_report = session_store.get_extra(current_token(), "informant_report")
        if isinstance(saved_report, dict):
            st.session_state["informant_report"] = saved_report
            st.session_state["informant_report_turn"] = saved_report.get("turn")
    saved_log = session_store.get_extra(current_token(), "memory_log")
    if isinstance(saved_log, list) and not st.session_state.get("auto_memory_log"):
        st.session_state["auto_memory_log"] = saved_log
    st.session_state.setdefault("informant_report_turn", 0)
    st.session_state.setdefault("call_reply", None)
    # Epochs invalidate in-flight companion workers across toggles, resets and
    # token changes.  They are session-only and random per page session.
    for epoch_key in (
        "profile_epoch",
        "emotion_epoch",
        "demo_epoch",
        "share_epoch",
        "personal_change_epoch",
    ):
        st.session_state.setdefault(epoch_key, uuid.uuid4().hex)
    initialize_observation_state()


def _reset_conversation() -> None:
    st.session_state["chat_messages"] = []
    st.session_state["user_turns"] = 0
    st.session_state["chat_completed"] = False
    st.session_state["pending_speech_ms"] = None
    st.session_state["empathy_turns_left"] = 0
    st.session_state["input_error"] = None
    st.session_state["deepseek_usage_tokens"] = 0
    st.session_state["asr_duration_ms"] = 0
    st.session_state.pop("tts_audio_cache", None)
    st.session_state["tts_autoplay_pending"] = None
    st.session_state["informant_report"] = None
    st.session_state["informant_report_turn"] = 0
    st.session_state.pop("crisis_flagged", None)
    st.session_state["crisis_events"] = []
    st.session_state.pop("crisis_check_pending", None)
    st.session_state.pop("call_reply", None)
    st.session_state.pop("call_pending_transcript", None)
    st.session_state.pop("call_transcript_confirmed", None)
    st.session_state.pop("call_session_had_utterance", None)
    st.session_state.pop("call_capture_note_pending", None)
    token = current_token()
    if token:
        session_store.clear_extra(token, "crisis_events")
        # A conversation reset discards its derived preferences/emotion with
        # it; these are never allowed to outlive the evidence they came from.
        session_store.clear_companion_data(token)
    for epoch_key in (
        "profile_epoch",
        "emotion_epoch",
        "demo_epoch",
        "share_epoch",
        "personal_change_epoch",
    ):
        st.session_state[epoch_key] = uuid.uuid4().hex
    st.session_state.pop("personal_change_notice", None)
    st.session_state.pop("personal_change_feedback", None)
    st.session_state.pop("companion_active_turn_ids", None)
    st.session_state.pop("pending_reply", None)
    reset_observation_state()


def _synchronize_mode(live_enabled: bool) -> None:
    previous_mode = st.session_state.get("active_api_mode")
    current_mode = "deepseek" if live_enabled else "local"
    if previous_mode is None:
        st.session_state["active_api_mode"] = current_mode
    elif previous_mode != current_mode:
        _reset_conversation()
        st.session_state["active_api_mode"] = current_mode
        st.session_state["mode_notice"] = tr("mode_changed")


def _mock_reply(user_turns: int) -> str:
    question_key = MOCK_QUESTION_KEYS[(user_turns - 1) % len(MOCK_QUESTION_KEYS)]
    return f"{tr('mock_thanks')} {tr(question_key)}"


_OBS_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dyadlink-obs")
_OBS_RESULTS: "queue.Queue[dict]" = queue.Queue()


def _obs_worker(api_key: str, content: str, language: str) -> None:
    note = extract_memory_with_key(api_key, content, language)
    if note:
        _OBS_RESULTS.put(note)


def _queue_observation(content: str) -> None:
    """Log observation notes without blocking the reply path.

    With a live key the DeepSeek extraction runs in a background thread and
    lands in ``auto_memory_log`` when a later pass drains the queue — the
    user never waits for it. Without a key the keyword fallback is instant
    and stays inline.
    """
    api_key = get_api_key()
    consent = bool(st.session_state.get(CONSENT_SESSION_KEY, False))
    if api_key and consent:
        import contextvars

        ctx = contextvars.copy_context()
        _OBS_POOL.submit(
            lambda: ctx.run(
                _obs_worker, api_key, content, get_response_language()
            )
        )
    else:
        _record_observation(content)


def _drain_observation_notes() -> None:
    """Move finished background extraction notes into the session log."""
    while True:
        try:
            note = _OBS_RESULTS.get_nowait()
        except queue.Empty:
            return
        st.session_state.setdefault("auto_memory_log", []).append(note)
        session_store.save_extra(
            current_token(), "memory_log", st.session_state["auto_memory_log"]
        )


def _record_observation(content: str) -> None:
    try:
        note = extract_memory_from_input(content)
    except Exception:
        return
    if isinstance(note, dict) and note.get("summary"):
        st.session_state.setdefault("auto_memory_log", []).append(note)
        session_store.save_extra(
            current_token(), "memory_log", st.session_state["auto_memory_log"]
        )


# ---------------------------------------------------------------------------
# Companion layer: private preference profile + per-turn emotion estimate
# ---------------------------------------------------------------------------
#
# Both branches are default-off and completely independent of the legacy
# ``empathy`` keyword.  Work runs on a small background pool and only ever
# becomes visible when a main-script drain finds the same token, switch epoch
# and consent still active.  The worker never touches ``st.session_state``.

_COMPANION_POOL = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="dyadlink-companion"
)
_COMPANION_RESULTS: "queue.Queue[dict]" = queue.Queue()


def _submit_companion(fn, *args, **kwargs) -> None:
    # The worker closures are plain Python callables; the pool future is
    # deliberately fire-and-forget.  Exceptions are captured inside workers.
    # A fresh thread starts with an empty Context, so copy the submitting
    # request's Context explicitly: rate_limit keys its daily counter by the
    # session token held in a ContextVar, and background extraction/emotion
    # calls must be billed to the person who sent the turn, never to the
    # anonymous fallback bucket.
    ctx = contextvars.copy_context()
    _COMPANION_POOL.submit(ctx.run, fn, *args, **kwargs)


def _profile_extract_worker(
    *,
    token: str,
    turn_id: str,
    text: str,
    epoch: str,
    api_key: str | None,
    live: bool,
) -> None:
    try:
        outcome = preferences.extract_preferences(
            text, api_key=api_key if live else None, live=live
        )
    except Exception:
        outcome = {"suggestions": [], "method": "local"}
    _COMPANION_RESULTS.put(
        {
            "kind": "profile",
            "token": token,
            "turn_id": turn_id,
            "turn_text": text,
            "epoch": epoch,
            "suggestions": outcome.get("suggestions", []),
            "method": outcome.get("method", "local"),
        }
    )


def _emotion_worker(
    *,
    token: str,
    turn_id: str,
    text: str,
    audio_bytes: bytes | None,
    demo: bool,
    epochs: dict[str, str],
    share_authorized: bool,
    api_key: str | None,
    live: bool,
) -> None:
    audio = bytes(audio_bytes) if audio_bytes else None
    if demo:
        text_adapter = emotion_assessment.demo_text_adapter
        audio_adapter = (
            emotion_assessment.demo_audio_adapter if audio else None
        )
    else:
        text_adapter = (
            emotion_assessment.DeepSeekTextAdapter(api_key)
            if live and api_key
            else None
        )
        audio_adapter = (
            emotion_assessment.real_audio_adapter if audio else None
        )
    try:
        event = emotion_assessment.evaluate_turn(
            turn_id=turn_id,
            text=text,
            audio_bytes=audio,
            text_adapter=text_adapter,
            audio_adapter=audio_adapter,
            now=time.time(),
        )
    except Exception:
        event = emotion_assessment.evaluate_turn(
            turn_id=turn_id, text=text, now=time.time()
        )
    _COMPANION_RESULTS.put(
        {
            "kind": "emotion",
            "token": token,
            "turn_id": turn_id,
            "demo": demo,
            "epochs": dict(epochs),
            "share_authorized": bool(share_authorized),
            "event": event,
        }
    )


def _begin_companion_turn(
    text: str,
    turn_id: str,
    audio_bytes: bytes | None = None,
    voice_features: dict | None = None,
    visual_features: dict | None = None,
    *,
    api_key: str | None = None,
    live: bool = False,
) -> tuple[dict, dict | None]:
    """Plan this reply and queue allowed background work for one accepted turn.

    Only called after the input passed every safety/scope gate and was really
    appended to the conversation. Returns the personalisation plan and an
    optional, transient personal-change cue for the reply request.
    """
    token = current_token()
    if not token:
        return {}, None
    try:
        settings = session_store.get_settings(token)
        now = time.time()
        plan: dict = {}
        change_cue = None
        if settings.get("profile_enabled"):
            def _plan_and_mark(record: dict) -> dict:
                built = preferences.build_plan(record, user_text=text, now=now)
                preferences.mark_plan_used(record, built, now=now)
                return built

            built = session_store.mutate_record(token, _plan_and_mark)
            plan = built if isinstance(built, dict) else {}
            epoch = st.session_state.get("profile_epoch", "")
            try:
                _submit_companion(
                    _profile_extract_worker,
                    token=token,
                    turn_id=turn_id,
                    text=text,
                    epoch=epoch,
                    api_key=api_key if live else None,
                    live=live,
                )
            except Exception:
                pass
        if settings.get("emotion_enabled"):
            demo = bool(st.session_state.get("emotion_demo_mode", False))
            epochs = {
                "emotion": st.session_state.get("emotion_epoch", ""),
                "demo": st.session_state.get("demo_epoch", ""),
                "share": st.session_state.get("share_epoch", ""),
            }
            try:
                _submit_companion(
                    _emotion_worker,
                    token=token,
                    turn_id=turn_id,
                    text=text,
                    audio_bytes=audio_bytes if audio_bytes else None,
                    demo=demo,
                    epochs=epochs,
                    share_authorized=bool(settings.get("family_share_enabled")),
                    api_key=api_key if live else None,
                    live=live,
                )
            except Exception:
                pass
        if settings.get("personal_change_enabled") and live:
            try:
                change_cue = personal_change.evaluate_turn(
                    token,
                    voice_features,
                    visual_features,
                )
            except Exception:
                change_cue = None
        return plan, change_cue
    except Exception:
        # Optional companion cues must never block or break a reply.
        return {}, None


def _drain_companion_results() -> bool:
    """Apply finished background results that are still authorised.

    Returns True when visible state changed (the main script uses this to
    refresh the page once after a worker lands).
    """
    changed = False
    token = current_token()
    while True:
        try:
            item = _COMPANION_RESULTS.get_nowait()
        except queue.Empty:
            return changed
        try:
            if not token or item.get("token") != token:
                continue
            kind = item.get("kind")
            if kind == "profile":
                if item.get("epoch") != st.session_state.get("profile_epoch"):
                    continue
                if not session_store.get_settings(token).get("profile_enabled"):
                    continue
                suggestions = item.get("suggestions") or []
                turn_id = item.get("turn_id")
                turn_text = item.get("turn_text") or ""
                now = time.time()

                def _apply(record: dict) -> bool:
                    state = preferences.ensure_profile_state(record)
                    if (
                        turn_id in state["processed_turns"]
                        or turn_id in state["rejected_turns"]
                    ):
                        return False
                    preferences.apply_suggestions(
                        record,
                        turn_id=turn_id,
                        turn_text=turn_text,
                        suggestions=suggestions,
                        now=now,
                    )
                    return True

                result = session_store.mutate_record(token, _apply)
                if result:
                    changed = True
            elif kind == "emotion":
                event = item.get("event")
                if not isinstance(event, dict):
                    continue
                demo = bool(item.get("demo"))
                epochs = item.get("epochs") or {}
                current = session_store.get_settings(token)
                if demo:
                    if not current.get("emotion_enabled"):
                        continue
                    if not st.session_state.get("emotion_demo_mode", False):
                        continue
                    if epochs.get("demo") != st.session_state.get("demo_epoch"):
                        continue

                    def _store_demo(record: dict) -> bool:
                        return emotion_assessment.store_emotion_event(
                            record,
                            event,
                            namespace=emotion_assessment.DEMO_NAMESPACE,
                            authorized=False,
                        )

                    if session_store.mutate_record(token, _store_demo):
                        changed = True
                    continue

                if epochs.get("emotion") != st.session_state.get("emotion_epoch"):
                    continue
                if epochs.get("share") != st.session_state.get("share_epoch"):
                    continue
                if not current.get("emotion_enabled"):
                    continue

                def _store_real(record: dict) -> bool:
                    live_settings = record.get("settings") or {}
                    if not isinstance(live_settings, dict):
                        return False
                    if not live_settings.get("emotion_enabled"):
                        return False
                    since = live_settings.get("family_share_since")
                    created = event.get("created_at")
                    shared = bool(
                        item.get("share_authorized")
                        and epochs.get("share")
                        == st.session_state.get("share_epoch")
                        and live_settings.get("family_share_enabled")
                        and isinstance(since, (int, float))
                        and not isinstance(since, bool)
                        and since > 0
                        and isinstance(created, (int, float))
                        and float(created) >= float(since)
                    )
                    return emotion_assessment.store_emotion_event(
                        record,
                        event,
                        namespace=emotion_assessment.EMOTION_NAMESPACE,
                        authorized=shared,
                    )

                if session_store.mutate_record(token, _store_real):
                    changed = True
        except Exception:
            # A corrupt/poison result is dropped; later results still drain.
            continue


def _attach_text_metrics(content: str) -> None:
    features = analyze_text(content)
    if not features:
        return
    st.session_state["chat_messages"][-1]["textual"] = features
    token = current_token()
    if token:
        baseline.record_sample(
            token,
            {
                key: value
                for key, value in features.items()
                if key in TRACKED_FEATURES
            },
        )


def _append_user_message(
    content: str,
    api_key: str | None,
    live_enabled: bool,
    defer_reply: bool = True,
    voice: bool = False,
    audio_bytes: bytes | None = None,
    voice_features: dict | None = None,
    visual_features: dict | None = None,
    turn_id: str | None = None,
) -> dict | None:
    clean_content = content.strip()
    if not clean_content:
        return
    st.session_state.pop("personal_change_notice", None)
    st.session_state.pop("personal_change_feedback", None)
    st.session_state["session_had_input"] = True

    pending_crisis_check = st.session_state.pop("crisis_check_pending", None)
    affirmed_check = bool(
        pending_crisis_check and confirms_crisis_check(clean_content)
    )
    rule_hit = detects_crisis(clean_content) or affirmed_check
    # Dual detection: the keyword rules are the always-on floor; the model
    # classifier is the second pass that catches indirect or euphemistic
    # expressions the regexes cannot enumerate. It runs only when the rules
    # are silent, and it can only add detections, never suppress them.
    model_hit = False
    if not rule_hit and api_key and live_enabled:
        model_hit = classify_crisis_with_model(api_key, clean_content)
    if rule_hit or model_hit:
        st.session_state["crisis_flagged"] = True
        st.session_state["obs_drawer_open"] = True
        events = st.session_state.setdefault("crisis_events", [])
        event_text = (
            f"{pending_crisis_check}\n{clean_content}"
            if affirmed_check
            else clean_content
        )
        event = crisis_event(event_text)
        events.append(event)
        session_store.save_extra(current_token(), "crisis_events", events)
        note = {
            "id": uuid.uuid4().hex[:12],
            "theme": "安全关注",
            "summary": tr("crisis_observation_note"),
            "ecog_dimension": "medication"
            if event["mentions_medication"]
            else "none",
            "risk_flag": "concern",
            "source_quote": event["quote"],
            "created_at": time.time(),
            "source": "local_safety_rule",
        }
        notes = st.session_state.setdefault("auto_memory_log", [])
        notes.append(note)
        session_store.save_extra(current_token(), "memory_log", notes)
        st.session_state["chat_messages"].append(
            {"role": "user", "content": clean_content, "scope_blocked": True}
        )
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("crisis_response"),
                "mode": "crisis",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    if detects_ambiguous_crisis(clean_content):
        st.session_state["crisis_check_pending"] = clean_content
        st.session_state["chat_messages"].append(
            {"role": "user", "content": clean_content, "scope_blocked": True}
        )
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("crisis_clarify_response"),
                "mode": "crisis-check",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    if detects_gas_hazard(clean_content):
        st.session_state["chat_messages"].append(
            {"role": "user", "content": clean_content, "scope_blocked": True}
        )
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("gas_emergency_response"),
                "mode": "gas-guard",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    if detects_emergency_symptom(clean_content):
        st.session_state["chat_messages"].append(
            {
                "role": "user",
                "content": clean_content,
                "scope_blocked": True,
                "medical_guarded": True,
            }
        )
        st.session_state["user_turns"] += 1
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("medical_emergency_response"),
                "mode": "medical-guard",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    if requires_medical_disclaimer(clean_content):
        st.session_state["chat_messages"].append(
            {
                "role": "user",
                "content": clean_content,
                "scope_blocked": True,
                "medical_guarded": True,
            }
        )
        st.session_state["user_turns"] += 1
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("medical_disclaimer"),
                "mode": "medical-guard",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    has_life_context = any(
        message.get("role") == "user" and not message.get("scope_blocked")
        for message in st.session_state["chat_messages"]
    )
    if is_out_of_scope_request(clean_content, has_life_context):
        st.session_state["chat_messages"].append(
            {"role": "user", "content": clean_content, "scope_blocked": True}
        )
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": tr("scope_refusal"),
                "mode": "scope-guard",
                "scope_blocked": True,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = (
            len(st.session_state["chat_messages"]) - 1
        )
        return

    turn_id = turn_id or uuid.uuid4().hex[:12]
    st.session_state["chat_messages"].append(
        {"role": "user", "content": clean_content, "mid": turn_id}
    )
    st.session_state["user_turns"] += 1
    user_turns = st.session_state["user_turns"]
    # Only accepted own turns reach this point, so guard-blocked crisis /
    # emergency / out-of-scope inputs never enter preference or emotion data.
    plan, change_cue = _begin_companion_turn(
        clean_content,
        turn_id,
        audio_bytes=audio_bytes,
        voice_features=voice_features,
        visual_features=visual_features,
        api_key=api_key,
        live=bool(live_enabled and api_key),
    )
    if change_cue:
        st.session_state["personal_change_notice"] = change_cue
    plan_for_reply = None if preferences.plan_is_empty(plan) else plan
    observation_context = (
        change_cue.get("reply_context") if isinstance(change_cue, dict) else None
    )
    _queue_observation(clean_content)
    _attach_text_metrics(clean_content)

    if is_emotionally_distressed(clean_content):
        st.session_state["empathy_turns_left"] = 3
    elif st.session_state["empathy_turns_left"] > 0:
        st.session_state["empathy_turns_left"] -= 1
    empathy_active = st.session_state["empathy_turns_left"] > 0

    if live_enabled and api_key and defer_reply:
        # Typed path: the reply streams during render so the user sees it
        # type out; _complete_pending_reply finishes the turn.
        st.session_state["pending_reply"] = {
            "user_turns": user_turns,
            "empathy": empathy_active,
            "plan": plan_for_reply,
            # Tie a captured plan to the profile epoch.  Switching the
            # profile branch off (or clearing/resetting) invalidates pending
            # personalisation immediately, even if it is switched back on
            # before this deferred reply finishes.
            "profile_epoch": st.session_state.get("profile_epoch", ""),
            "observation_context": observation_context,
            "personal_change_epoch": st.session_state.get(
                "personal_change_epoch", ""
            ),
        }
        st.session_state["chat_completed"] = False
        return

    if live_enabled and api_key and voice:
        # Voice turns generate asynchronously: the LLM streams on a
        # background thread while each finished sentence is synthesised
        # in parallel. The browser polls with lightweight pings while it
        # waits, and ``_drain_voice_turn`` pushes audio segments to the
        # call UI as they land — the first sentence typically starts
        # playing while the model is still writing the second. Guarded
        # paths above stay synchronous; so does the typed path.
        meta: dict[str, int] = {}
        messages_snapshot = [
            dict(message) for message in st.session_state["chat_messages"]
        ]
        stream = generate_reply_stream(
            api_key,
            messages_snapshot,
            user_turns,
            response_language=get_response_language(),
            empathy=empathy_active,
            meta=meta,
            voice=True,
            personalization_plan=plan_for_reply,
            observation_context=observation_context,
        )
        tts_voice = get_tts_voice(get_speech_language())
        turn_key = f"vt-{time.time_ns()}"
        state = register_turn(turn_key)

        def _work() -> None:
            run_voice_turn(
                state,
                stream,
                lambda sentence: _synth(sentence, tts_voice),
                meta=meta,
            )

        start_background(_work)
        _schedule_informant_report(api_key, live_enabled, user_turns)
        return {"async": True, "turn_key": turn_key}

    if live_enabled and api_key:
        try:
            result = generate_reply(
                api_key,
                st.session_state["chat_messages"],
                user_turns,
                response_language=get_response_language(),
                empathy=empathy_active,
                voice=voice,
                personalization_plan=plan_for_reply,
                observation_context=observation_context,
            )
            reply = result.content
            mode = "deepseek"
            if result.total_tokens is not None:
                st.session_state["deepseek_usage_tokens"] += result.total_tokens
            if contains_disallowed_content(reply):
                reply = tr("scope_refusal")
                mode = "scope-guard"
        except DeepSeekBudgetExceeded:
            st.session_state["input_error"] = tr("budget_fallback")
            reply = _mock_reply(user_turns)
            mode = "local-fallback"
        except DeepSeekServiceError as error:
            st.session_state["input_error"] = localize_service_error(str(error))
            reply = _mock_reply(user_turns)
            mode = "local-fallback"
    else:
        reply = _mock_reply(user_turns)
        mode = "local-demo"

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": reply,
            "mode": mode,
            "speech_language": get_speech_language(),
        }
    )
    st.session_state["tts_autoplay_pending"] = (
        len(st.session_state["chat_messages"]) - 1
    )
    st.session_state["chat_completed"] = False
    if voice:
        _schedule_informant_report(api_key, live_enabled, user_turns)
        return None
    _maybe_generate_informant_report(api_key, live_enabled, user_turns)
    return None


def _complete_pending_reply(
    container: "st.delta_generator.DeltaGenerator",
    api_key: str | None,
    live_enabled: bool,
) -> None:
    """Render + finish a deferred reply (``pending_reply`` session key)."""
    pending = st.session_state.pop("pending_reply", None)
    if not pending or not (live_enabled and api_key):
        if pending:
            # Consent/key vanished between submit and render — fall back.
            reply = _mock_reply(pending["user_turns"])
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply,
                    "mode": "local-demo",
                    "speech_language": get_speech_language(),
                }
            )
            st.session_state["tts_autoplay_pending"] = (
                len(st.session_state["chat_messages"]) - 1
            )
        return

    user_turns = pending["user_turns"]
    meta: dict[str, int] = {}
    pieces: list[str] = []
    # A plan captured when the turn was accepted is used only if the profile
    # branch is still on at reply time; switching it off must take effect for
    # the pending reply immediately.
    plan_for_reply = pending.get("plan")
    if preferences.plan_is_empty(plan_for_reply):
        plan_for_reply = None
    elif not session_store.get_settings(current_token()).get("profile_enabled"):
        plan_for_reply = None
    elif pending.get("profile_epoch") != st.session_state.get("profile_epoch"):
        plan_for_reply = None
    change_settings = session_store.get_settings(current_token())
    observation_context = personal_change.reply_context_if_current(
        pending.get("observation_context"),
        enabled=bool(change_settings.get("personal_change_enabled")),
        captured_epoch=pending.get("personal_change_epoch"),
        current_epoch=st.session_state.get("personal_change_epoch"),
    )

    def _accumulate(stream):
        for piece in stream:
            pieces.append(piece)
            yield piece

    mode = "deepseek"
    with container:
        with st.chat_message("assistant", avatar=_COMPANION_AVATAR):
            try:
                stream = generate_reply_stream(
                    api_key,
                    st.session_state["chat_messages"],
                    user_turns,
                    response_language=get_response_language(),
                    empathy=pending["empathy"],
                    meta=meta,
                    personalization_plan=plan_for_reply,
                    observation_context=observation_context,
                )
                st.write_stream(_accumulate(stream))
            except DeepSeekBudgetExceeded:
                st.session_state["input_error"] = tr("budget_fallback")
                mode = "local-fallback"
            except DeepSeekServiceError as error:
                st.session_state["input_error"] = localize_service_error(
                    str(error)
                )
                mode = "local-fallback"

    reply = "".join(pieces).strip()
    if mode == "local-fallback" and not reply:
        reply = _mock_reply(user_turns)
    if not reply:
        st.session_state["input_error"] = tr("call_error")
        reply = _mock_reply(user_turns)
        mode = "local-fallback"
    if mode == "deepseek" and contains_disallowed_content(reply):
        # Streamed text can't be unshown, but it never reaches history.
        reply = tr("scope_refusal")
        mode = "scope-guard"
    if isinstance(meta.get("total_tokens"), int):
        st.session_state["deepseek_usage_tokens"] += meta["total_tokens"]

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": reply,
            "mode": mode,
            "speech_language": get_speech_language(),
        }
    )
    st.session_state["tts_autoplay_pending"] = (
        len(st.session_state["chat_messages"]) - 1
    )
    st.session_state["chat_completed"] = False
    _maybe_generate_informant_report(api_key, live_enabled, user_turns)
    st.rerun()


def _schedule_informant_report(
    api_key: str | None,
    live_enabled: bool,
    user_turns: int,
) -> None:
    """Voice-path informant report: generate off the reply critical path.

    Same cadence rules as ``_maybe_generate_informant_report``, but the LLM
    call runs on the voice thread pool and the result is folded into session
    state by ``_drain_informant_reports`` on a later rerun — the caller is
    already listening to the reply by then.
    """
    if not live_enabled or not api_key:
        return
    if user_turns < INFORMANT_REPORT_INTERVAL:
        return
    if user_turns % INFORMANT_REPORT_INTERVAL != 0:
        return
    if st.session_state.get("informant_report_turn") == user_turns:
        return
    pending = st.session_state.setdefault("_pending_reports", [])
    if any(not item["future"].done() for item in pending):
        return
    messages_snapshot = [dict(message) for message in st.session_state["chat_messages"]]
    language = get_response_language()
    sensor_context = sensor_context_text()
    key = api_key

    def _work() -> dict:
        return generate_informant_summary(
            key,
            messages_snapshot,
            response_language=language,
            sensor_context=sensor_context,
        )

    pending.append({"turn": user_turns, "future": start_background(_work)})
    # Mark immediately so concurrent reruns don't schedule duplicates; a
    # failed generation simply skips this round (best effort, fails open).
    st.session_state["informant_report_turn"] = user_turns


def _drain_informant_reports(wait: bool = False) -> None:
    """Fold finished background informant reports into session state."""
    pending = st.session_state.get("_pending_reports")
    if not pending:
        return
    remaining = []
    for item in pending:
        future = item["future"]
        if not future.done() and not wait:
            remaining.append(item)
            continue
        try:
            report = future.result(timeout=20 if wait else 0)
        except Exception:
            continue
        if isinstance(report, dict) and report.get("summary"):
            total_tokens = report.get("total_tokens")
            if type(total_tokens) is int and total_tokens >= 0:
                st.session_state["deepseek_usage_tokens"] += total_tokens
            st.session_state["informant_report"] = {
                "turn": item["turn"],
                "generated_at": time.time(),
                **report,
            }
    st.session_state["_pending_reports"] = remaining


def _generate_informant_report(
    api_key: str | None,
    live_enabled: bool,
    user_turns: int,
    manual: bool = False,
) -> bool:
    if not live_enabled or not api_key:
        if manual:
            st.session_state["input_error"] = tr("summary_requires_ai")
        return False

    try:
        with st.spinner(tr("summarizing")):
            report = generate_informant_summary(
                api_key,
                st.session_state["chat_messages"],
                response_language=get_response_language(),
                sensor_context=sensor_context_text(),
            )
    except DeepSeekBudgetExceeded:
        st.session_state["input_error"] = tr("budget_fallback")
        return False
    except DeepSeekServiceError as error:
        st.session_state["input_error"] = localize_service_error(str(error))
        return False

    total_tokens = report.get("total_tokens")
    if type(total_tokens) is int and total_tokens >= 0:
        st.session_state["deepseek_usage_tokens"] += total_tokens

    st.session_state["informant_report"] = {
        "turn": user_turns,
        "generated_at": time.time(),
        **report,
    }
    st.session_state["informant_report_turn"] = user_turns
    session_store.save_extra(
        current_token(), "informant_report", st.session_state["informant_report"]
    )
    return True


def _maybe_generate_informant_report(
    api_key: str | None,
    live_enabled: bool,
    user_turns: int,
) -> None:
    if not live_enabled or not api_key:
        return
    if user_turns < INFORMANT_REPORT_INTERVAL:
        return
    if user_turns % INFORMANT_REPORT_INTERVAL != 0:
        return
    if st.session_state.get("informant_report_turn") == user_turns:
        return
    # Turn count alone is meaningless — five one-word answers carry no
    # evidence. Require a minimum volume of the visitor's own narration
    # since the last report before summarising anything for family.
    last_turn = int(st.session_state.get("informant_report_turn") or 0)
    user_chars = 0
    seen = 0
    for message in st.session_state.get("chat_messages", []):
        if message.get("role") != "user" or message.get("scope_blocked"):
            continue
        seen += 1
        if seen > last_turn and isinstance(message.get("content"), str):
            user_chars += len(message["content"])
    if user_chars < 200:
        return
    _generate_informant_report(api_key, live_enabled, user_turns, manual=False)


def _maybe_greet(api_key: str | None, live_enabled: bool) -> None:
    """One welcome-back greeting per session when prior history exists.

    Only fires before the session's first input — a greeting appended
    after a fresh turn would land below the user's own message.
    """
    if st.session_state.get("greeting_done"):
        return
    if st.session_state.get("session_had_input"):
        st.session_state["greeting_done"] = True
        return
    messages = st.session_state["chat_messages"]
    has_user = any(
        message.get("role") == "user" and not message.get("scope_blocked")
        for message in messages
    )
    if not has_user:
        return
    st.session_state["greeting_done"] = True
    greeting = None
    if live_enabled and api_key:
        try:
            greeting = generate_greeting(
                api_key,
                messages,
                response_language=get_response_language(),
            )
        except DeepSeekServiceError:
            greeting = None
    if not greeting:
        greeting = tr("greeting_fallback")
    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": greeting,
            "mode": "greeting",
            "ui_only": True,
            "speech_language": get_speech_language(),
        }
    )


_COMPANION_AVATAR = str(
    Path(__file__).resolve().parents[1] / "static" / "ui" / "xiaoban-face.webp"
)


def _render_yard(api_key: str | None, live_enabled: bool) -> tuple[bool, bool]:
    """Empty-state home: the companion in the yard and two big call buttons.

    Returns (video_clicked, voice_clicked).
    """
    sensor_ok = bool(st.session_state.get("sensor_consent", False))
    with st.container(key="yard"):
        friend, talk = st.columns([1, 1.5], gap="medium", vertical_alignment="center")
        friend.markdown(
            '<div class="bz-friendspace" aria-hidden="true"></div>',
            unsafe_allow_html=True,
        )
        with talk:
            st.markdown(
                f'<div class="bz-bubble"><h1>{escape(tr("hero_hello"))}</h1></div>',
                unsafe_allow_html=True,
            )
            with st.container(key="hero_actions"):
                voice_col, video_col = st.columns(2, gap="small")
                with voice_col:
                    voice = st.button(
                        f":material/call: {tr('sx_cta_voice')}",
                        key="hero_voice_cta",
                        disabled=(not live_enabled) or not sensor_ok,
                        help=(
                            tr("call_needs_sensor_consent") if not sensor_ok
                            else (None if live_enabled else tr("call_needs_key"))
                        ),
                        width="stretch",
                    )
                with video_col:
                    video = st.button(
                        f":material/videocam: {tr('sx_cta_video')}",
                        key="hero_video_cta",
                        disabled=not sensor_ok,
                        help=None if sensor_ok else tr("call_needs_sensor_consent"),
                        width="stretch",
                    )
                if not sensor_ok:
                    # Tooltips are invisible on touch devices — the reason must be
                    # plain text next to the dead buttons, not hidden behind hover.
                    st.caption(tr("call_needs_sensor_consent"))
            _render_topic_card(api_key, live_enabled)
            st.markdown(
                f'<p class="bz-note">{escape(tr("sx_copy"))}</p>',
                unsafe_allow_html=True,
            )
    return video, voice


def _render_topic_card(api_key: str | None, live_enabled: bool) -> None:
    """Rotating daily prompt for an empty conversation."""
    if st.session_state["chat_messages"]:
        return
    topics = tr("daily_topics")
    if not isinstance(topics, list) or not topics:
        return
    index = date.today().toordinal() % len(topics)
    with st.container(border=True, key="topic_card"):
        st.markdown(f"#### {tr('home_title')}")
        st.markdown(f"**{escape(topics[index])}**")
        if st.button(
            tr("topic_start"),
            key="topic_card_start",
            type="primary",
            width="content",
        ):
            # The companion asks the question — the visitor never "said" it,
            # so it must not enter the chat as a user message.
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": topics[index],
                    "mode": "topic-prompt",
                    "ui_only": True,
                    "speech_language": get_speech_language(),
                }
            )
            st.rerun()


def _tts_rate() -> str:
    """Speech rate for the elder population: slow by default, persisted."""
    return "-20%" if st.session_state.get("tts_slow", True) else "+0%"


def _synth(text: str, voice: str) -> bytes:
    return synthesize_speech(text, voice, rate=_tts_rate())


def _play_message_button(message: dict, message_index: int) -> None:
    """Manual replay control shown when autoplay is off — audio is only
    synthesized on demand, which doubles as a data-saving mode."""
    if st.session_state.get("tts_autoplay", True):
        return
    if message.get("role") != "assistant" or message.get("ui_only"):
        return
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return
    if st.button(
        tr("tts_play"),
        key=f"tts_play_{message_index}",
        width="content",
    ):
        language = message.get("speech_language", get_speech_language())
        cache = st.session_state.setdefault("tts_audio_cache", {})
        cache_key = f"{message_index}:{language}"
        try:
            audio = cache.get(cache_key)
            if audio is None:
                with st.spinner(tr("speaking")):
                    audio = _synth(content, get_tts_voice(language))
                cache[cache_key] = audio
            st.session_state["tts_manual_audio"] = autoplay_audio_html(audio)
        except TTSError:
            st.warning(tr("tts_error"))


def _render_crisis_hotlines() -> None:
    language = get_ui_language()
    if language == "zh-Hans":
        links = (
            ("12356 · 心理援助", "tel:12356"),
            ("120 · 急救", "tel:120"),
        )
    elif language == "zh-Hant":
        links = (
            ("2389 2222 · 撒瑪利亞防止自殺會", "tel:23892222"),
            ("2382 0000 · 生命熱線", "tel:23820000"),
            ("18111 · 情緒通", "tel:18111"),
            ("999 · 緊急求助", "tel:999"),
        )
    else:
        links = (
            ("988 · Call or text (US/Canada)", "tel:988"),
            ("911 · Emergency (US/Canada)", "tel:911"),
        )
    st.caption(tr("crisis_hotlines_heading"))
    columns = st.columns(min(2, len(links)))
    for index, (label, url) in enumerate(links):
        with columns[index % len(columns)]:
            st.markdown(f"[{label}]({url})")


def _render_conversation(api_key: str | None, live_enabled: bool) -> None:
    manual_audio = st.session_state.pop("tts_manual_audio", None)
    if manual_audio:
        st.markdown(manual_audio, unsafe_allow_html=True)
    messages = st.session_state["chat_messages"]
    if not messages:
        return

    highlight_quote = st.session_state.get("highlight_quote") or ""
    for message_index, message in enumerate(messages):
        with st.chat_message(
            message["role"],
            avatar=_COMPANION_AVATAR if message["role"] == "assistant" else None,
        ):
            if message["role"] == "assistant" and message.get("mode") == "crisis":
                st.markdown(
                    f'<div class="crisis-card">{escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(tr("crisis_badge"))
                _render_crisis_hotlines()
                _autoplay_assistant_message(message, message_index)
                _play_message_button(message, message_index)
                continue
            if message["role"] == "assistant" and message.get("mode") == "gas-guard":
                st.markdown(
                    f'<div class="crisis-card">{escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
                _autoplay_assistant_message(message, message_index)
                _play_message_button(message, message_index)
                continue
            if message["role"] == "assistant" and message.get("mode") == "crisis-check":
                st.markdown(
                    f'<div class="crisis-card">{escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
                _autoplay_assistant_message(message, message_index)
                _play_message_button(message, message_index)
                continue
            if (
                message["role"] == "assistant"
                and message.get("mode") == "scope-guard"
            ):
                st.markdown(
                    f'<div class="scope-guide-card">{escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(tr("scope_badge"))
                _autoplay_assistant_message(message, message_index)
                _play_message_button(message, message_index)
                topic_keys = (
                    ("scope_topic_mood", "scope_prompt_mood"),
                    ("scope_topic_routine", "scope_prompt_routine"),
                    ("scope_topic_memory", "scope_prompt_memory"),
                )
                for label_key, prompt_key in topic_keys:
                    if st.button(
                        tr(label_key),
                        key=f"scope_topic_{message_index}_{label_key}",
                        width="stretch",
                    ):
                        _append_user_message(tr(prompt_key), api_key, live_enabled)
                        st.rerun()
                continue

            if (
                highlight_quote
                and message["role"] == "user"
                and isinstance(message.get("content"), str)
                and highlight_quote[:60] in message["content"]
            ):
                st.markdown(
                    f'<div class="msg-highlight">{escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("mode") == "deepseek":
                    st.caption(tr("ai_badge"))
                elif message.get("mode") in {"local-demo", "local-fallback"}:
                    st.caption(tr("local_badge"))
                elif message.get("mode") == "vision-note":
                    st.caption(tr("vision_note_badge"))
                elif message.get("mode") == "greeting":
                    st.caption(tr("greeting_badge"))
                _autoplay_assistant_message(message, message_index)
                _play_message_button(message, message_index)


def _autoplay_assistant_message(
    message: dict[str, str],
    message_index: int,
) -> None:
    if not st.session_state.get("tts_autoplay", True):
        return
    if st.session_state.get("tts_autoplay_pending") != message_index:
        return

    st.session_state["tts_autoplay_pending"] = None
    language = message.get("speech_language", get_speech_language())
    cache = st.session_state.setdefault("tts_audio_cache", {})
    cache_key = f"{message_index}:{language}"
    try:
        audio = cache.get(cache_key)
        if audio is None:
            with st.spinner(tr("speaking")):
                audio = _synth(
                    message["content"],
                    get_tts_voice(language),
                )
            cache[cache_key] = audio
        st.markdown(autoplay_audio_html(audio), unsafe_allow_html=True)
    except TTSError:
        st.warning(tr("tts_error"))


_VOCAL_BASELINE_KEYS = (
    "pause_per_min",
    "mean_pause_s",
    "f0_sd_st",
    "silence_ratio",
)
_VOCAL_STORED_KEYS = (
    "duration_s",
    "voiced_ratio",
    "silence_ratio",
    "pause_count",
    "pause_per_min",
    "mean_pause_s",
    "f0_sd_st",
)


def _attach_speech_metric(
    transcript: str,
    speech_ms: int | float | None,
    *,
    turn_id: str | None = None,
    voice_features: dict | None = None,
) -> None:
    if not isinstance(speech_ms, (int, float)) or speech_ms <= 0:
        return
    chars = len("".join(transcript.split()))
    if not chars:
        return
    cpm = round(chars / (speech_ms / 60000.0), 1)
    target = None
    for message in reversed(st.session_state["chat_messages"]):
        if (
            message.get("role") == "user"
            and not message.get("scope_blocked")
            and (turn_id is None or message.get("mid") == turn_id)
        ):
            target = message
            break
    if target is None:
        return
    target["speech_cpm"] = cpm
    target["speech_ms"] = round(speech_ms)
    if isinstance(voice_features, dict):
        target["vocal"] = {
            key: voice_features[key]
            for key in _VOCAL_STORED_KEYS
            if isinstance(voice_features.get(key), (int, float))
            and not isinstance(voice_features.get(key), bool)
        }
    token = current_token()
    if not token:
        return
    features = {
        key: voice_features[key]
        for key in _VOCAL_BASELINE_KEYS
        if isinstance(voice_features, dict)
        and isinstance(voice_features.get(key), (int, float))
        and not isinstance(voice_features.get(key), bool)
    }
    if features:
        baseline.record_sample(token, features)


def _close_vision_frame(*_args: object, **_kwargs: object) -> None:
    _finalize_call_capture_note()
    st.session_state["vision_frame_open"] = False
    st.session_state.pop("call_reply", None)
    st.session_state.pop("vision_dialog_capture_done", None)
    st.session_state.pop("call_session_had_utterance", None)


def _finalize_call_capture_note() -> None:
    capture = st.session_state.pop("call_capture_note_pending", None)
    if not isinstance(capture, dict):
        return
    capture_id = capture.get("capture_id")
    st.session_state.setdefault("chat_messages", []).append(
        {
            "role": "assistant",
            "content": tr(
                "vision_chat_note"
                if capture.get("face_ratio") is not None
                else "voice_chat_note"
            ),
            "mode": "vision-note",
            "ui_only": True,
            "vision_capture_id": capture_id,
        }
    )


def _call_reply_payload(
    reply_id: object,
    text: str,
    audio_bytes: bytes | None = None,
    audio_segments: list[bytes] | None = None,
    timings: dict[str, int] | None = None,
    done: bool = True,
) -> dict[str, object]:
    return {
        "id": reply_id,
        "text": text,
        "audio_b64": (
            base64.b64encode(audio_bytes).decode("ascii")
            if audio_bytes
            else None
        ),
        "audio_segments": (
            [base64.b64encode(segment).decode("ascii") for segment in audio_segments]
            if audio_segments
            else None
        ),
        "timings": timings or None,
        # Progressive voice turns push the same id repeatedly with growing
        # segment lists; ``done`` tells the component it can stop polling.
        "done": done,
    }


def _prepare_call_greeting() -> None:
    """Synthesise the companion's pick-up greeting before the dialog opens.

    Runs in the button-click pass so the greeting rides along with the
    component's very first render. Doing this inside the dialog instead
    needs a mid-pass rerun, which remounts the not-yet-established
    component (double getUserMedia, flickering mic/camera light).
    """
    language = get_speech_language()
    text = tr("call_greeting_yue" if language == "yue" else "call_greeting")
    audio = None
    try:
        audio = _synth(text, get_tts_voice(language))
    except TTSError:
        pass
    st.session_state["call_reply"] = _call_reply_payload(
        f"greeting-{int(time.time() * 1000)}", text, audio
    )


_VOCAL_FEATURE_KEYS = {
    "duration_s": (0.0, 60.0),
    "voiced_ratio": (0.0, 1.0),
    "silence_ratio": (0.0, 1.0),
    "pause_count": (0.0, 1000.0),
    "pause_per_min": (0.0, 600.0),
    "mean_pause_s": (0.0, 60.0),
    "f0_sd_st": (0.0, 24.0),
    "clipping_ratio": (0.0, 1.0),
    "periodicity_ratio": (0.0, 1.0),
    "spectral_flatness": (0.0, 1.0),
}


def _valid_client_vocal(value: object) -> dict[str, float] | None:
    """Accept vocal biomarkers computed on-device — after validation.

    The browser port of ``analyze_wav`` is numerically identical, but the
    client is still an untrusted input channel: only the expected keys,
    finite numbers inside physiologically sane ranges, nothing else.
    """
    if not isinstance(value, dict) or not value:
        return None
    clean: dict[str, float] = {}
    for key, val in value.items():
        bounds = _VOCAL_FEATURE_KEYS.get(key)
        if bounds is None or not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        if val != val or val in (float("inf"), float("-inf")):  # NaN/inf
            continue
        if not (bounds[0] <= float(val) <= bounds[1]):
            continue
        clean[key] = float(val)
    return clean or None


def _handle_call_utterance(
    res: object,
    api_key: str | None,
    live_enabled: bool,
) -> None:
    """Turn a finished call-mode utterance into a chat reply.

    Runs inside the camera dialog fragment. The WAV clip is transcribed by
    DeepSeek ASR, routed through the same guarded ``_append_user_message``
    pipeline as typed input (crisis/medical/scope guards included), and the
    reply is synthesised to speech and handed back to the component via
    ``data.call_reply``. A fragment rerun pushes the new data to the
    already-mounted component so it can play the reply.
    """
    # Accept a legacy speculative event from an already-mounted component;
    # current clients upload cloud audio only once, with the finished turn.
    cloud_asr_ok = bool(st.session_state.get("cloud_asr_consent", False))
    if hasattr(res, "get"):
        spec = res.get("spec_utterance") if cloud_asr_ok else None
        if isinstance(spec, dict):
            spec_ts = spec.get("ts")
            spec_pcm = spec.get("pcm")
            spec_key = f"{current_token()}:{spec_ts}"
            already = spec_ts == st.session_state.get("call_last_spec_ts")
            if (
                isinstance(spec_ts, (int, float))
                and isinstance(spec_pcm, str)
                and spec_pcm
                and not already
                and api_key
                and live_enabled
            ):
                st.session_state["call_last_spec_ts"] = spec_ts
                try:
                    spec_audio = base64.b64decode(spec_pcm, validate=True)
                except (ValueError, TypeError):
                    spec_audio = b""
                if spec_audio:
                    start_speculative_asr(
                        spec_key,
                        spec_audio,
                        lambda: transcribe_audio(spec_audio, api_key),
                    )
    utterance = res.get("utterance") if hasattr(res, "get") else None
    if not isinstance(utterance, dict):
        return
    utterance_id = utterance.get("ts")
    confirmed = st.session_state.get("call_transcript_confirmed")
    pending_transcript = st.session_state.get("call_pending_transcript")
    is_confirmed = (
        isinstance(confirmed, dict) and confirmed.get("id") == utterance_id
    )
    if (
        utterance_id is None
        or (
            utterance_id == st.session_state.get("call_last_utterance_ts")
            and not is_confirmed
        )
        or (
            isinstance(pending_transcript, dict)
            and pending_transcript.get("id") == utterance_id
            and not is_confirmed
        )
    ):
        return
    st.session_state["call_last_utterance_ts"] = utterance_id

    def _reply(text: str, audio: bytes | None = None) -> None:
        st.session_state["call_reply"] = _call_reply_payload(
            utterance_id, text, audio
        )
        try:
            st.rerun(scope="fragment")
        except StreamlitInvalidLayoutContextError:
            # The dialog body can also run inside a full-app rerun (e.g. a
            # chat message sent mid-call); fall back to an app-scoped rerun.
            st.rerun()

    # Two mutually exclusive payload shapes: {text} means the browser's
    # on-device recognizer already transcribed the clip and the audio never
    # left the device; {pcm} means server-side ASR is needed. Validate the
    # client text like any other untrusted input.
    if is_confirmed:
        local_text = str(confirmed.get("text", "")).strip()[:600] or None
        if local_text is None:
            return
    else:
        local_text = utterance.get("text")
        if isinstance(local_text, str):
            local_text = local_text.strip()[:600] or None
        else:
            local_text = None

    audio_bytes = b""
    spec_entry = None
    if local_text is None and not cloud_asr_ok:
        # The clip must not be transcribed without the explicit cloud-ASR
        # consent — the server refuses even though the client also gates
        # the upload. Tell the user how to proceed instead of failing silent.
        _reply(tr("cloud_asr_needed"))
        return
    if local_text is None:
        pcm_b64 = utterance.get("pcm")
        spec_ref = utterance.get("spec_ts")
        if isinstance(pcm_b64, str) and pcm_b64:
            try:
                audio_bytes = base64.b64decode(pcm_b64, validate=True)
            except (ValueError, TypeError):
                audio_bytes = b""
        if isinstance(spec_ref, (int, float)):
            # The clip already went up mid-silence; its transcription has
            # been running during the remaining silence window and is
            # usually finished — this is where the latency win lands. A
            # cache miss is harmless: the pcm bytes ride along as fallback.
            spec_entry = claim_speculative_asr(f"{current_token()}:{spec_ref}")
        if not audio_bytes and spec_entry is None:
            return

    if not live_enabled or not api_key:
        _reply(tr("call_needs_key"))
        return

    turn_t0 = time.perf_counter()
    try:
        from modules.tts_persistent import prewarm

        prewarm()
    except Exception:
        pass
    if is_confirmed:
        transcription = TranscriptionResult(
            text=local_text,
            duration_ms=int((pending_transcript or {}).get("duration_ms") or 0),
        )
        asr_ms = int((pending_transcript or {}).get("asr_ms") or 0)
    elif local_text is not None:
        # On-device transcription: zero ASR cost, zero audio upload. The
        # duration estimate comes from the component's utterance timing.
        dur = utterance.get("dur_ms")
        dur_ms = int(dur) if isinstance(dur, (int, float)) and 0 < dur < 60000 else 0
        transcription = TranscriptionResult(text=local_text, duration_ms=dur_ms)
        asr_ms = 0
    else:
        try:
            if spec_entry is not None:
                # Usually already done — the wait here is typically zero.
                try:
                    transcription = spec_entry["future"].result(timeout=20)
                except Exception:
                    # Speculative attempt failed: retry synchronously with
                    # the cached bytes rather than dropping the turn.
                    transcription = transcribe_audio(spec_entry["audio"], api_key)
                asr_ms = 0  # overlapped with the silence window
            else:
                with st.spinner(tr("call_thinking")):
                    transcription = transcribe_audio(audio_bytes, api_key)
                asr_ms = int((time.perf_counter() - turn_t0) * 1000)
        except DeepSeekBudgetExceeded:
            _reply(tr("budget_fallback"))
            return
        except DeepSeekServiceError as error:
            print(f"[home] server ASR failed (has_audio={bool(audio_bytes)}, spec={spec_entry is not None}): {error!r}", flush=True)
            _reply(localize_service_error(str(error)))
            return

    if not is_confirmed:
        st.session_state["call_pending_transcript"] = {
            "id": utterance_id,
            "text": transcription.text[:600],
            "duration_ms": transcription.duration_ms,
            "asr_ms": asr_ms,
        }
        try:
            st.rerun(scope="fragment")
        except StreamlitInvalidLayoutContextError:
            st.rerun()
        return

    st.session_state.pop("call_pending_transcript", None)
    st.session_state.pop("call_transcript_confirmed", None)
    st.session_state["call_session_had_utterance"] = True
    st.session_state["asr_duration_ms"] += transcription.duration_ms
    client_vocal = _valid_client_vocal(utterance.get("vocal"))
    voice_features = client_vocal
    vocal_source = audio_bytes or (spec_entry or {}).get("audio") or b""
    if not client_vocal:
        # Fall back to the already-consented server clip when browser
        # features are missing or invalid; this is transient analysis only.
        try:
            voice_features = analyze_wav(vocal_source) if vocal_source else None
        except Exception:
            voice_features = None

    token = current_token()
    settings = session_store.get_settings(token)
    visual_features = (
        personal_change.sanitize_visual_turn(utterance.get("visual"))
        if settings.get("personal_change_enabled")
        else {}
    )

    # Live voice turns generate asynchronously: guards and the user-message
    # bookkeeping run synchronously inside _append_user_message, then the
    # LLM+TTS pipeline continues on a background thread. This fragment run
    # ends immediately; the browser's reply pings drive the reruns that
    # push audio segments as they land (_drain_voice_turn).
    turn_audio = b""
    if local_text is None:
        turn_audio = audio_bytes or (spec_entry or {}).get("audio") or b""
    turn_id = uuid.uuid4().hex[:12]
    voice_turn_result = _append_user_message(
        transcription.text,
        api_key,
        live_enabled,
        defer_reply=False,
        voice=True,
        audio_bytes=turn_audio or None,
        voice_features=voice_features,
        visual_features=visual_features,
        turn_id=turn_id,
    )
    _attach_speech_metric(
        transcription.text,
        transcription.duration_ms,
        turn_id=turn_id,
        voice_features=voice_features,
    )

    if voice_turn_result and voice_turn_result.get("async"):
        st.session_state["_active_voice_turn"] = {
            "key": voice_turn_result["turn_key"],
            "utterance_id": utterance_id,
            "asr_ms": asr_ms,
            "t0": turn_t0,
            "pushed_segments": 0,
        }
        return

    reply_message = st.session_state["chat_messages"][-1]
    if reply_message.get("role") != "assistant":
        _reply(tr("call_error"))
        return
    # The reply audio plays inside the call frame, so suppress the
    # page-level autoplay that _append_user_message queued.
    st.session_state["tts_autoplay_pending"] = None
    reply_text = reply_message.get("content") or ""
    reply_lang = reply_message.get("speech_language") or get_speech_language()
    segments: list[bytes] = []
    reply_audio = None
    if not segments:
        # Fallbacks (local demo, guard refusals, TTS failures) still speak
        # via one whole-text synthesis.
        try:
            with st.spinner(tr("speaking")):
                reply_audio = _synth(
                    reply_text,
                    get_tts_voice(reply_lang),
                )
        except TTSError:
            pass
    timings = {
        "asr_ms": asr_ms,
        "llm_ms": int((voice_turn_result or {}).get("llm_ms") or 0),
        "tts_ms": int((voice_turn_result or {}).get("tts_ms") or 0),
        "server_ms": int((time.perf_counter() - turn_t0) * 1000),
    }
    _reply_payload = _call_reply_payload(
        utterance_id, reply_text, reply_audio,
        audio_segments=segments or None, timings=timings,
    )
    st.session_state["call_reply"] = _reply_payload
    try:
        st.rerun(scope="fragment")
    except StreamlitInvalidLayoutContextError:
        st.rerun()


def _drain_voice_turn() -> None:
    """Push progress of the asynchronous voice turn into the call UI.

    Runs on every dialog-fragment rerun. While a turn is in flight the
    browser posts lightweight pings (only while it waits), and each ping
    rerun lands here: newly finished audio segments are appended to the
    ``call_reply`` payload under the same reply id, so playback starts
    with the first sentence instead of the complete reply.
    """
    active = st.session_state.get("_active_voice_turn")
    if not active:
        return
    state = get_turn(active["key"])
    if state is None:
        st.session_state.pop("_active_voice_turn", None)
        return
    snap = state.snapshot()
    pushed = int(active.get("pushed_segments") or 0)
    segments = snap["segments"]
    new_segments = segments[pushed:]
    text = (snap["final_text"] or snap["text"] or "").strip()

    if new_segments or (snap["done"] and not active.get("finalized")):
        timings = {
            "asr_ms": int(active.get("asr_ms") or 0),
            "llm_ms": int(snap["llm_ms"] or 0),
            "tts_ms": int(snap["tts_ms"] or 0),
            "server_ms": int((time.perf_counter() - active["t0"]) * 1000),
        }
        st.session_state["call_reply"] = _call_reply_payload(
            active["utterance_id"],
            text,
            audio_segments=segments or None,
            timings=timings,
            done=bool(snap["done"]),
        )
        active["pushed_segments"] = len(segments)

    if snap["done"] and not active.get("finalized"):
        active["finalized"] = True
        error = snap["error"]
        final_text = (snap["final_text"] or "").strip()
        if error is not None and not final_text:
            # Partial replies are still coherent — sentences complete as
            # units — so a truncated answer beats a generic fallback.
            final_text = (snap["text"] or "").strip()
        if not final_text:
            if isinstance(error, DeepSeekBudgetExceeded):
                st.session_state["input_error"] = tr("budget_fallback")
            elif error is not None:
                st.session_state["input_error"] = localize_service_error(str(error))
            final_text = _mock_reply(st.session_state["user_turns"])
            mode = "local-fallback"
            # The fallback text never went through TTS; speak it whole.
            try:
                audio = _synth(
                    final_text, get_tts_voice(get_speech_language())
                )
            except TTSError:
                audio = None
            payload = dict(st.session_state.get("call_reply") or {})
            payload["text"] = final_text
            payload["audio_b64"] = (
                base64.b64encode(audio).decode("ascii") if audio else None
            )
            payload["done"] = True
            st.session_state["call_reply"] = payload
        else:
            mode = "deepseek"
        total_tokens = snap["total_tokens"]
        if type(total_tokens) is int and total_tokens >= 0:
            st.session_state["deepseek_usage_tokens"] += total_tokens
        if mode == "deepseek" and contains_disallowed_content(final_text):
            final_text = tr("scope_refusal")
            mode = "scope-guard"
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": final_text,
                "mode": mode,
                "speech_language": get_speech_language(),
            }
        )
        st.session_state["tts_autoplay_pending"] = None
        st.session_state["chat_completed"] = False
        drop_turn(active["key"])
        st.session_state.pop("_active_voice_turn", None)


def _vision_dialog_body() -> None:
    """Chat-page video-call frame: live preview + waveform + captions.

    Runs inside a ``st.dialog`` fragment, so component state updates only
    rerun this body — captures and call turns are handled without touching
    the page.
    """
    voice_only = st.session_state.get("call_kind") == "voice"
    try:
        from modules.tts_persistent import prewarm

        prewarm()
    except Exception:
        pass
    _drain_observation_notes()
    _drain_informant_reports()
    _drain_companion_results()
    _drain_voice_turn()
    vision_error = st.session_state.pop("vision_error", None)
    if vision_error == "too_short":
        st.warning(tr("mm_error_too_short"))
    elif vision_error:
        st.warning(tr("mm_error_generic"))
    api_key = get_api_key()
    live_enabled = bool(
        api_key and st.session_state.get(CONSENT_SESSION_KEY, False)
    )
    personal_change_enabled = bool(
        session_store.get_settings(current_token()).get("personal_change_enabled")
    )
    res = mount_vision_observer(
        # One-click start: tapping the 视频/语音 button is itself the explicit
        # action (after the settings-level camera/mic consent). A second
        # "start" click inside the dialog only confused people.
        autostart=True,
        key="vision_dialog_voice" if voice_only else "vision_dialog_capture",
        mode="call",
        video=not voice_only,
        call_reply=st.session_state.get("call_reply"),
        cloud_asr_consent=bool(st.session_state.get("cloud_asr_consent", False)),
        slow_speech=bool(
            session_store.get_settings(current_token()).get("slow_speech_enabled")
        ),
        personal_change_enabled=personal_change_enabled,
        dev_mode=bool(
            session_store.get_settings(current_token()).get("vision_dev_mode_enabled")
        ),
    )
    capture = record_result(res)
    if capture is not None:
        # record_result only reports a capture once; remember it so the
        # confirmation + Done button survive later fragment reruns.
        st.session_state["vision_dialog_capture_done"] = True
    if st.session_state.get("vision_dialog_capture_done"):
        if st.session_state.get("call_session_had_utterance"):
            st.success(tr("vision_recorded_caption"))
        else:
            st.info(tr("call_no_content_saved"))
        if st.button(
            tr("vision_done_close"),
            key="vision_dialog_done",
            type="primary",
            width="stretch",
        ):
            _finalize_call_capture_note()
            st.session_state["vision_frame_open"] = False
            st.session_state.pop("call_reply", None)
            st.session_state.pop("vision_dialog_capture_done", None)
            st.session_state.pop("call_session_had_utterance", None)
            st.rerun()
    pending_transcript = st.session_state.get("call_pending_transcript")
    if isinstance(pending_transcript, dict):
        transcript_id = pending_transcript.get("id")
        st.caption(tr("call_transcript_review"))
        edited_text = st.text_area(
            tr("call_transcript_review"),
            value=str(pending_transcript.get("text", "")),
            key=f"call_transcript_edit_{transcript_id}",
            max_chars=600,
            height=100,
            label_visibility="collapsed",
        )
        if st.button(
            tr("call_transcript_confirm"),
            key=f"call_transcript_confirm_{transcript_id}",
            type="primary",
            disabled=not edited_text.strip(),
            width="stretch",
        ):
            st.session_state["call_transcript_confirmed"] = {
                **pending_transcript,
                "text": edited_text.strip(),
            }
    _handle_call_utterance(res, api_key, live_enabled)


def main() -> None:
    _initialize_state()
    _drain_observation_notes()
    _drain_informant_reports()
    if _drain_companion_results():
        st.rerun()
    _drain_voice_turn()
    sync_browser_history()
    sync_captures()
    api_key = get_api_key()
    consent = bool(st.session_state.get(CONSENT_SESSION_KEY, False))
    live_enabled = bool(api_key and consent)
    _maybe_greet(api_key, live_enabled)
    render_brand(tr("home_brand"))
    hero_video = hero_voice = False
    if st.session_state["chat_messages"]:
        st.markdown(
            f'<h1 class="page-title">{tr("home_title")}</h1>',
            unsafe_allow_html=True,
        )
    else:
        hero_video, hero_voice = _render_yard(api_key, live_enabled)
    components.html(
        """
        <script>
        (function () {
          var COUNT = __COUNT__;
          var doc = parent.document;
          var win = parent;
          function lastMsg() {
            var m = doc.querySelectorAll('[data-testid="stChatMessage"]');
            return m.length ? m[m.length - 1] : null;
          }
          function go(smooth) {
            var el = lastMsg();
            if (el) el.scrollIntoView({behavior: smooth ? 'smooth' : 'auto', block: 'start'});
          }
          function retryGo(times, interval) {
            var n = 0;
            var t = setInterval(function () {
              n += 1;
              var el = lastMsg();
              if (el) el.scrollIntoView({behavior: 'auto', block: 'start'});
              if (n >= times) clearInterval(t);
            }, interval);
          }
          if (win.__dyadIntroDone === undefined) {
            win.__dyadIntroDone = true;
            win.__dyadCount = COUNT;
            // Built in the parent page so its timer survives this helper
            // iframe being replaced by the next rerun.
            new win.Function(`
              // Keep the empty home at the top while it settles; a real tap,
              // scroll or key press hands control back to the visitor.
              var touched = false;
              ['pointerdown', 'wheel', 'touchstart', 'keydown'].forEach(function (name) {
                window.addEventListener(name, function (event) {
                  if (event.isTrusted) touched = true;
                }, true);
              });
              function toTop() {
                var el = document.querySelector('.stMain');
                if (!el) return;
                // Streamlit sticks to the bottom until it sees an upward gesture.
                el.dispatchEvent(new WheelEvent('wheel', {deltaY: -100, bubbles: true}));
                el.scrollTop = 0;
              }
              toTop();
              var tries = 0;
              var timer = setInterval(function () {
                tries += 1;
                if (touched || tries > 24 || document.querySelector('[data-testid="stChatMessage"]')) {
                  clearInterval(timer);
                } else {
                  toTop();
                }
              }, 250);
            `)();
            if (COUNT > 0) {
              setTimeout(function () { go(true); }, 900);
              setTimeout(function () { retryGo(5, 400); }, 2000);
            }
          } else if (COUNT !== win.__dyadCount) {
            win.__dyadCount = COUNT;
            go(true);
            retryGo(6, 400);
          }
        })();
        </script>
        """.replace("__COUNT__", str(len(st.session_state["chat_messages"]))),
        height=0,
    )
    if not api_key:
        st.info(f"{tr('local_mode')} {tr('local_voice_off')}")

    _synchronize_mode(live_enabled)
    mode_notice = st.session_state.pop("mode_notice", None)
    if mode_notice:
        st.info(mode_notice)
    if st.session_state["input_error"]:
        st.warning(st.session_state.pop("input_error"))
    if st.session_state.get("empathy_turns_left", 0) > 0:
        st.markdown(
            "<style>.stApp { background-image: linear-gradient(rgba(255, 214, 150, 0.45), "
            'rgba(255, 214, 150, 0.45)), url("app/static/ui/yard.svg") !important; }</style>',
            unsafe_allow_html=True,
        )
    if st.session_state.get("crisis_flagged"):
        st.markdown(
            f'<div class="crisis-banner">{escape(tr("crisis_banner"))}</div>',
            unsafe_allow_html=True,
        )

    with st.sidebar:
        render_preferences_panel()
    conversation = st.container()
    with conversation:
        _render_conversation(api_key, live_enabled)

    if st.session_state["user_turns"] >= SUMMARY_BUTTON_AFTER_TURNS:
        if st.button(
            tr("summary_button"),
            type="primary",
            width="stretch",
            key="summary_button",
        ):
            _generate_informant_report(
                api_key,
                live_enabled,
                st.session_state["user_turns"],
                manual=True,
            )
            st.rerun()

    drawer_open = st.session_state.get("obs_drawer_open", False)
    with st.container(key="obs_drawer_btn"):
        if st.button(
            tr("observation_title"),
            key="obs_drawer_button",
            width="content",
        ):
            st.session_state["obs_drawer_open"] = not drawer_open
            st.rerun()
    if drawer_open:
        st.markdown(
            '<span class="obs-open-marker" aria-hidden="true"></span>',
            unsafe_allow_html=True,
        )
    with st.container(key="observation_drawer"):
        if st.button(tr("obs_drawer_close"), key="obs_drawer_close_btn"):
            st.session_state["obs_drawer_open"] = False
            st.rerun()
        render_observation_panel()

    voice_clicked = video_clicked = False
    sensor_ok = st.session_state.get("sensor_consent", False)
    with st.bottom:
        # Video and voice sit beside the text box as peers — no hidden menu.
        # Each keyed wrapper becomes a flex child of the bottom row (see
        # theme.py), ordered video first, then voice.
        with st.container(key="video_call_btn"):
            video_clicked = st.button(
                f":material/videocam: {tr('video_call_short')}",
                key="video_call_button",
                disabled=not sensor_ok,
                help=None if sensor_ok else tr("call_needs_sensor_consent"),
                width="stretch",
            )
        with st.container(key="voice_call_btn"):
            voice_clicked = st.button(
                f":material/call: {tr('voice_call_short')}",
                key="voice_call_button",
                disabled=(not live_enabled) or not sensor_ok,
                help=(
                    tr("call_needs_key") if not live_enabled
                    else (None if sensor_ok else tr("call_needs_sensor_consent"))
                ),
                width="stretch",
            )
    voice_clicked = voice_clicked or hero_voice
    video_clicked = video_clicked or hero_video
    if not st.session_state.get("sensor_consent", False):
        voice_clicked = video_clicked = False
    if voice_clicked or video_clicked:
        # Fresh call session — drop any stale reply/capture flag so an old
        # reply never replays inside the new frame.
        st.session_state["call_kind"] = "voice" if voice_clicked else "video"
        st.session_state["call_session_had_utterance"] = False
        st.session_state.pop("call_capture_note_pending", None)
        st.session_state["vision_frame_open"] = True
        st.session_state.pop("call_reply", None)
        st.session_state.pop("vision_dialog_capture_done", None)
        if live_enabled:
            _prepare_call_greeting()
        st.rerun()

    is_voice_call = st.session_state.get("call_kind") == "voice"
    vision_dialog = st.dialog(
        tr("voice_dialog_title" if is_voice_call else "vision_dialog_title"),
        width="large",
        dismissible=True,
        icon=":material/call:" if is_voice_call else ":material/videocam:",
        on_dismiss=_close_vision_frame,
    )(_vision_dialog_body)
    if st.session_state.get("vision_frame_open"):
        vision_dialog()

    submission = st.chat_input(
        tr("chat_placeholder"),
        key="conversation_input",
        max_chars=1500,
        accept_audio=bool(st.session_state.get("sensor_consent", False)),
    )

    typed_text = ""
    audio_file = None
    if submission:
        if hasattr(submission, "text"):
            typed_text = submission.text or ""
            audio_file = getattr(submission, "audio", None)
        elif isinstance(submission, str):
            typed_text = submission

    if audio_file is not None and not st.session_state.get("sensor_consent", False):
        # Mic permission is off: the input must not even render the mic, and
        # a crafted or stale submission is rejected here as well.
        audio_file = None
    if audio_file is not None and not st.session_state.get("cloud_asr_consent", False):
        st.warning(tr("cloud_asr_needed"))
        audio_file = None
    if audio_file is not None:
        # Voice message straight from the chat input — no camera, no call
        # dialog. Transcribed by the same ASR, then routed through the exact
        # same guarded pipeline as typed text (PII / crisis / medical / scope).
        if not api_key:
            st.warning(tr("call_needs_key"))
        else:
            try:
                audio_bytes = audio_file.read()
            except Exception:
                audio_bytes = b""
            if audio_bytes:
                try:
                    with st.spinner(tr("call_thinking")):
                        transcription = transcribe_audio(audio_bytes, api_key)
                except DeepSeekBudgetExceeded:
                    st.warning(tr("budget_fallback"))
                    transcription = None
                except DeepSeekServiceError as error:
                    st.warning(localize_service_error(str(error)))
                    transcription = None
                if transcription and transcription.text.strip():
                    st.session_state["asr_duration_ms"] += transcription.duration_ms
                    try:
                        st.session_state["pending_vocal"] = analyze_wav(audio_bytes)
                    except Exception:
                        st.session_state.pop("pending_vocal", None)
                    heard = transcription.text.strip()
                    pii_kinds = detect_pii(heard)
                    if pii_kinds and st.session_state.get("pii_confirmed_text") != heard:
                        # Hold the vocal payload back with the message itself —
                        # if the user discards, its metrics must not leak onto
                        # some later unrelated turn.
                        st.session_state["pii_pending_text"] = heard
                        st.session_state["pii_pending_kinds"] = pii_kinds
                        st.session_state.pop("pending_vocal", None)
                        st.session_state["pending_speech_ms"] = None
                    else:
                        # Same streaming reply path as typed text: the answer
                        # types out in chat and is read aloud per the autoplay
                        # setting — the voice input only changes how the user
                        # spoke, not how the companion answers.
                        # The acoustic branch may look at *this* user's
                        # server-transcribed clip only.  Browser-local ASR
                        # takes the other branch above and never sets
                        # audio_bytes here, so it stays text-only.
                        voice_features = st.session_state.pop("pending_vocal", None)
                        turn_id = uuid.uuid4().hex[:12]
                        _append_user_message(
                            heard,
                            api_key,
                            live_enabled,
                            audio_bytes=audio_bytes,
                            voice_features=voice_features,
                            turn_id=turn_id,
                        )
                        _attach_speech_metric(
                            heard,
                            transcription.duration_ms,
                            turn_id=turn_id,
                            voice_features=voice_features,
                        )
                    st.rerun()
    elif typed_text and typed_text.strip():
        pii_kinds = detect_pii(typed_text)
        if pii_kinds and not st.session_state.get("pii_confirmed_text") == typed_text:
            st.session_state["pii_pending_text"] = typed_text
            st.session_state["pii_pending_kinds"] = pii_kinds
        else:
            st.session_state.pop("pii_pending_text", None)
            st.session_state.pop("pii_pending_kinds", None)
            _append_user_message(typed_text, api_key, live_enabled)
        st.rerun()

    pending_pii = st.session_state.get("pii_pending_text")
    if pending_pii:
        kinds = st.session_state.get("pii_pending_kinds") or []
        st.warning(tr("pii_warning"))
        edit_col, send_col, discard_col = st.columns(3)
        with send_col:
            if st.button(tr("pii_send_anyway"), key="pii_send_anyway"):
                st.session_state["pii_confirmed_text"] = pending_pii
                st.session_state.pop("pii_pending_text", None)
                st.session_state.pop("pii_pending_kinds", None)
                _append_user_message(pending_pii, api_key, live_enabled)
                st.rerun()
        with discard_col:
            if st.button(tr("pii_discard"), key="pii_discard"):
                st.session_state.pop("pii_pending_text", None)
                st.session_state.pop("pii_pending_kinds", None)
                st.session_state.pop("pii_confirmed_text", None)
                st.rerun()
        with edit_col:
            st.caption(tr("pii_edit_hint"))

    _complete_pending_reply(conversation, api_key, live_enabled)


if __name__ == "__main__":
    main()
