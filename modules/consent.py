import streamlit as st

from modules import session_store
from modules.browser_history import (
    clear_all_storage,
    current_token,
    read_consent_state,
    set_consent_storage,
)
from modules.companion_controls import render_companion_controls
from modules.i18n import render_language_selector, tr
from modules.ui import toggle_with_help
from modules.ui import render_brand


CONSENT_SESSION_KEY = "external_processing_consent_v5"
CONSENT_TERMINATED_KEY = "external_processing_consent_terminated"


def _infer_region_from_ip() -> str | None:
    """Best-effort region guess from the visitor's IP, cached per session.

    Reads the client address from the proxy headers Streamlit Cloud sets,
    then asks ipwho.is for just the country code. Local/private addresses
    and any network failure fall back to None so the language-based guess
    takes over. Only the country code is used; the lookup result is not
    stored beyond the session.
    """
    if "_ip_region" in st.session_state:
        return st.session_state["_ip_region"]
    region = None
    try:
        headers = getattr(getattr(st, "context", None), "headers", None) or {}
        forwarded = ""
        for key in ("X-Forwarded-For", "x-forwarded-for"):
            value = headers.get(key)
            if value:
                forwarded = value
                break
        ip = forwarded.split(",")[0].strip() if forwarded else ""
        if ip and not ip.startswith(("127.", "10.", "192.168.", "169.254.")) and not ip.startswith("172."):
            import json as _json
            import urllib.request

            request = urllib.request.Request(
                f"https://ipwho.is/{ip}?fields=success,country_code",
                headers={"User-Agent": "DyadLink/1.0"},
            )
            with urllib.request.urlopen(request, timeout=2.5) as response:
                data = _json.loads(response.read().decode("utf-8"))
            if data.get("success"):
                region = {"CN": "cn", "HK": "hk"}.get(
                    str(data.get("country_code") or "").upper(), "other"
                )
    except Exception:
        region = None
    st.session_state["_ip_region"] = region
    return region
CLOUD_ASR_CONSENT_VERSION = 2


def _load_cloud_asr_consent(settings: dict) -> bool:
    """Require explicit consent for the cloud-only call transcription path."""
    if settings.get("cloud_asr_consent_version") != CLOUD_ASR_CONSENT_VERSION:
        settings["cloud_asr_consent"] = False
        settings["cloud_asr_consent_version"] = CLOUD_ASR_CONSENT_VERSION
        session_store.save_settings(current_token(), settings)
    return bool(settings.get("cloud_asr_consent", False))


def _save_sensor_consent(enabled: bool) -> None:
    st.session_state["sensor_consent"] = enabled
    settings = session_store.get_settings(current_token())
    settings["sensor_consent"] = enabled
    session_store.save_settings(current_token(), settings)


def _on_sensor_toggle() -> None:
    requested = bool(st.session_state.get("sensor_consent_toggle"))
    current = bool(st.session_state.get("sensor_consent"))
    if requested and not current:
        st.session_state["sensor_consent_toggle"] = False
        st.session_state["sensor_consent_confirmation_pending"] = True
    elif not requested and current:
        _save_sensor_consent(False)
        st.session_state.pop("sensor_consent_confirmation_pending", None)


def _clear_conversation_state() -> None:
    keys = (
        "chat_messages",
        "user_turns",
        "chat_completed",
        "input_error",
        "deepseek_usage_tokens",
        "asr_duration_ms",
        "tts_audio_cache",
        "tts_autoplay_pending",
        "active_api_mode",
        "mode_notice",
        "deepseek_consent",
        "sensor_consent",
        "sensor_consent_toggle",
        "sensor_consent_confirmation_pending",
        "cloud_asr_consent",
        "cloud_asr_consent_toggle",
        "consent_check_cloud_asr",
        "cloud_asr_consent_toggle_v2",
        "consent_check_cloud_asr_v2",
        "consent_check_data_v3",
        "consent_check_text",
        "auto_memory_log",
        "informant_report",
        "informant_report_turn",
        "browser_history",
        "browser_history_loaded",
        "browser_history_cleared_ts",
        "vision_captures",
        "vision_last_capture_id",
        "vision_error",
        "profile_enabled",
        "emotion_enabled",
        "family_share_enabled",
        "family_account_share_enabled",
        "family_account_share_enabled_toggle",
        "personal_change_enabled",
        "emotion_demo_mode",
        "profile_epoch",
        "emotion_epoch",
        "demo_epoch",
        "share_epoch",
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
        "pending_reply",
        "call_pending_transcript",
        "call_transcript_confirmed",
        "call_reply",
        "call_session_had_utterance",
        "call_capture_note_pending",
        "profile_enabled_toggle",
        "emotion_enabled_toggle",
        "family_share_enabled_toggle",
        "personal_change_enabled_toggle",
        "emotion_demo_mode_toggle",
        "profile_backfill_done",
        "companion_active_turn_ids",
    )
    for key in keys:
        st.session_state.pop(key, None)


def _render_exit_screen() -> None:
    render_brand(tr("exit_brand"))
    st.markdown(
        f'<h1 class="page-title">{tr("exit_title")}</h1>'
        f'<p class="page-copy">{tr("exit_copy")}</p>',
        unsafe_allow_html=True,
    )
    if st.button(tr("exit_back"), key="exit_back_button"):
        st.session_state[CONSENT_TERMINATED_KEY] = False
        st.rerun()
    st.stop()


def render_required_consent() -> None:
    if st.session_state.get(CONSENT_TERMINATED_KEY):
        _render_exit_screen()
    if st.session_state.get(CONSENT_SESSION_KEY):
        return
    if read_consent_state() == "1":
        settings = session_store.get_settings(current_token())
        # The previous consent only allowed DeepSeek as a fallback when the
        # local model was unavailable. Cloud ASR is now the sole call path,
        # so require a fresh, explicit voice-upload choice before restoring
        # consented use of the app.
        if settings.get("cloud_asr_consent_version") == CLOUD_ASR_CONSENT_VERSION:
            st.session_state[CONSENT_SESSION_KEY] = True
            st.session_state["sensor_consent"] = bool(
                settings.get("sensor_consent", False)
            )
            st.session_state["cloud_asr_consent"] = bool(
                settings.get("cloud_asr_consent", False)
            )
            if isinstance(settings.get("user_region"), str):
                st.session_state["user_region"] = settings["user_region"]
            return

    with st.container(key="consent_panel"):
        render_language_selector(in_sidebar=False)
        render_brand(tr("consent_brand"))
        st.markdown(
            f'<h1 class="consent-title">{tr("consent_title")}</h1>'
            f'<p class="consent-copy">{tr("consent_copy")}</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- {tr('consent_point_ai')}\n"
            f"- {tr('consent_point_camera')}\n"
            f"- {tr('consent_point_medical')}\n"
            f"- {tr('consent_point_control')}"
        )
        st.markdown(
            f"[DeepSeek {tr('privacy_link')}](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-privacy-policy.html)"
            f" · [{tr('microsoft_policy')}](https://privacy.microsoft.com/privacystatement)"
        )
        data_consent = st.checkbox(
            tr("consent_check_data"),
            key="consent_check_data_v3",
            value=False,
        )
        sensor_consent = st.checkbox(
            tr("consent_check_sensor"), key="consent_check_sensor", value=False
        )
        st.session_state["sensor_consent"] = bool(sensor_consent)
        st.session_state["cloud_asr_consent"] = bool(data_consent)
        # Language is not location: hotline and gas-emergency numbers follow
        # this explicit choice, not the interface language.
        region_ids = ("cn", "hk", "other")
        inferred = _infer_region_from_ip() or {"zh-CN": "cn", "yue": "hk"}.get(
            st.session_state.get("speech_language", "zh-CN"), "other"
        )
        # Follow the language inference until the visitor deliberately picks
        # a different region: if the current selection still equals what was
        # inferred last time, the selector is "untouched" and re-infers.
        prev_inferred = st.session_state.get("_region_inferred")
        widget_val = st.session_state.get("consent_region_select")
        if widget_val not in region_ids or widget_val == prev_inferred:
            st.session_state["consent_region_select"] = inferred
        st.session_state["_region_inferred"] = inferred
        region_choice = st.selectbox(
            tr("region_label"),
            options=region_ids,
            format_func=lambda rid: tr(f"region_{rid}"),
            key="consent_region_select",
            help=tr("region_help"),
        )
        st.session_state["user_region"] = region_choice
        agree_column, decline_column = st.columns(2, gap="medium")
        with agree_column:
            agree = st.button(
                tr("agree_enter"),
                type="primary",
                key="accept_external_processing",
                width="stretch",
                disabled=not data_consent,
                help=None if data_consent else tr("consent_check_text_required"),
            )
        with decline_column:
            decline = st.button(
                tr("decline_exit"),
                key="decline_external_processing",
                width="stretch",
            )

    if agree:
        set_consent_storage()
        token = current_token()
        settings = session_store.get_settings(token)
        settings["sensor_consent"] = bool(sensor_consent)
        settings["cloud_asr_consent"] = bool(data_consent)
        settings["cloud_asr_consent_version"] = CLOUD_ASR_CONSENT_VERSION
        settings["user_region"] = st.session_state.get("user_region", "cn")
        session_store.save_settings(token, settings)
        st.session_state[CONSENT_SESSION_KEY] = True
        st.session_state[CONSENT_TERMINATED_KEY] = False
        st.session_state.pop("deepseek_consent", None)
        st.rerun()
    if decline:
        st.session_state[CONSENT_SESSION_KEY] = False
        st.session_state[CONSENT_TERMINATED_KEY] = True
        st.session_state.pop("deepseek_consent", None)
        st.rerun()
    st.stop()


def render_consent_controls() -> None:
    if not st.session_state.get(CONSENT_SESSION_KEY):
        return
    with st.sidebar:
        if "sensor_consent" not in st.session_state:
            st.session_state["sensor_consent"] = bool(
                session_store.get_settings(current_token()).get("sensor_consent", False)
            )
        sensor_now = bool(st.session_state.get("sensor_consent", False))
        sensor_new = toggle_with_help(
            tr("sensor_toggle"),
            value=sensor_now,
            key="sensor_consent_toggle",
            help_text=tr("sensor_toggle_help"),
            on_change=_on_sensor_toggle,
        )
        if st.session_state.get("sensor_consent_confirmation_pending"):
            @st.dialog(tr("sensor_confirm_title"), width="small")
            def _confirm_sensor_enable() -> None:
                st.write(tr("sensor_confirm_copy"))
                yes, no = st.columns(2)
                with yes:
                    if st.button(
                        tr("sensor_confirm_yes"),
                        type="primary",
                        key="sensor_confirm_yes",
                    ):
                        _save_sensor_consent(True)
                        st.session_state["sensor_consent_toggle"] = True
                        st.session_state.pop("sensor_consent_confirmation_pending", None)
                        st.rerun()
                with no:
                    if st.button(tr("sensor_confirm_no"), key="sensor_confirm_no"):
                        st.session_state.pop(
                            "sensor_consent_confirmation_pending", None
                        )
                        st.rerun()

            _confirm_sensor_enable()
        if "user_region" not in st.session_state:
            saved_region = session_store.get_settings(current_token()).get(
                "user_region"
            )
            st.session_state["user_region"] = (
                saved_region if saved_region in ("cn", "hk", "other") else "cn"
            )
        region_ids = ("cn", "hk", "other")
        region_new = st.selectbox(
            tr("region_label"),
            options=region_ids,
            index=region_ids.index(st.session_state["user_region"]),
            format_func=lambda rid: tr(f"region_{rid}"),
            key="settings_region_select",
            help=tr("region_help"),
        )
        if region_new != st.session_state["user_region"]:
            st.session_state["user_region"] = region_new
            token = current_token()
            settings = session_store.get_settings(token)
            settings["user_region"] = region_new
            session_store.save_settings(token, settings)
        if "cloud_asr_consent" not in st.session_state:
            st.session_state["cloud_asr_consent"] = _load_cloud_asr_consent(
                session_store.get_settings(current_token())
            )
        cloud_now = bool(st.session_state.get("cloud_asr_consent", False))
        cloud_new = toggle_with_help(
            tr("cloud_asr_toggle"),
            value=cloud_now,
            key="cloud_asr_consent_toggle_v2",
            help_text=tr("cloud_asr_toggle_help"),
        )
        if cloud_new != cloud_now:
            st.session_state["cloud_asr_consent"] = cloud_new
            token = current_token()
            settings = session_store.get_settings(token)
            settings["cloud_asr_consent"] = cloud_new
            session_store.save_settings(token, settings)
            st.rerun()
        if "tts_autoplay" not in st.session_state:
            st.session_state["tts_autoplay"] = bool(
                session_store.get_settings(current_token()).get("tts_autoplay", False)
            )
        tts_now = bool(st.session_state.get("tts_autoplay", False))
        tts_new = toggle_with_help(
            tr("tts_autoplay_label"),
            value=tts_now,
            key="tts_autoplay_toggle",
            help_text=tr("tts_autoplay_help"),
        )
        if tts_new != tts_now:
            st.session_state["tts_autoplay"] = tts_new
            token = current_token()
            settings = session_store.get_settings(token)
            settings["tts_autoplay"] = tts_new
            session_store.save_settings(token, settings)
            st.rerun()
        if "tts_slow" not in st.session_state:
            st.session_state["tts_slow"] = bool(
                session_store.get_settings(current_token()).get("tts_slow", True)
            )
        slow_now = bool(st.session_state.get("tts_slow", True))
        slow_new = toggle_with_help(
            tr("tts_slow_label"),
            value=slow_now,
            key="tts_slow_toggle",
            help_text=tr("tts_slow_help"),
        )
        if slow_new != slow_now:
            st.session_state["tts_slow"] = slow_new
            token = current_token()
            settings = session_store.get_settings(token)
            settings["tts_slow"] = slow_new
            session_store.save_settings(token, settings)
            st.rerun()
        render_companion_controls()
        if st.button(
            tr("revoke_exit"),
            key="withdraw_external_processing_consent",
            width="stretch",
        ):
            _clear_conversation_state()
            clear_all_storage()
            st.session_state[CONSENT_SESSION_KEY] = False
            st.session_state[CONSENT_TERMINATED_KEY] = True
            st.rerun()
