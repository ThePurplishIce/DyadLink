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
from modules.ui import render_brand


CONSENT_SESSION_KEY = "external_processing_consent_v3"
CONSENT_TERMINATED_KEY = "external_processing_consent_terminated"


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
        st.session_state[CONSENT_SESSION_KEY] = True
        settings = session_store.get_settings(current_token())
        st.session_state["sensor_consent"] = bool(settings.get("sensor_consent", False))
        st.session_state["cloud_asr_consent"] = bool(settings.get("cloud_asr_consent", False))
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
            f"- {tr('consent_point_control')}"
        )
        st.markdown(
            f"[DeepSeek {tr('privacy_link')}](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-privacy-policy.html)"
            f" · [{tr('microsoft_policy')}](https://privacy.microsoft.com/privacystatement)"
        )
        text_consent = st.checkbox(
            tr("consent_check_text"), key="consent_check_text", value=False
        )
        sensor_consent = st.checkbox(
            tr("consent_check_sensor"), key="consent_check_sensor", value=False
        )
        st.session_state["sensor_consent"] = bool(sensor_consent)
        cloud_asr_consent = st.checkbox(
            tr("consent_check_cloud_asr"), key="consent_check_cloud_asr", value=False
        )
        st.session_state["cloud_asr_consent"] = bool(cloud_asr_consent)
        agree_column, decline_column = st.columns(2, gap="medium")
        with agree_column:
            agree = st.button(
                tr("agree_enter"),
                type="primary",
                key="accept_external_processing",
                width="stretch",
                disabled=not text_consent,
                help=None if text_consent else tr("consent_check_text_required"),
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
        settings["cloud_asr_consent"] = bool(cloud_asr_consent)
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
        sensor_new = st.toggle(
            tr("sensor_toggle"),
            value=sensor_now,
            key="sensor_consent_toggle",
            help=tr("sensor_toggle_help"),
        )
        if sensor_new != sensor_now:
            st.session_state["sensor_consent"] = sensor_new
            token = current_token()
            settings = session_store.get_settings(token)
            settings["sensor_consent"] = sensor_new
            session_store.save_settings(token, settings)
            st.rerun()
        if "cloud_asr_consent" not in st.session_state:
            st.session_state["cloud_asr_consent"] = bool(
                session_store.get_settings(current_token()).get("cloud_asr_consent", False)
            )
        cloud_now = bool(st.session_state.get("cloud_asr_consent", False))
        cloud_new = st.toggle(
            tr("cloud_asr_toggle"),
            value=cloud_now,
            key="cloud_asr_consent_toggle",
            help=tr("cloud_asr_toggle_help"),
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
                session_store.get_settings(current_token()).get("tts_autoplay", True)
            )
        tts_now = bool(st.session_state.get("tts_autoplay", True))
        tts_new = st.toggle(
            tr("tts_autoplay_label"),
            value=tts_now,
            key="tts_autoplay_toggle",
            help=tr("tts_autoplay_help"),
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
        slow_new = st.toggle(
            tr("tts_slow_label"),
            value=slow_now,
            key="tts_slow_toggle",
            help=tr("tts_slow_help"),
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
