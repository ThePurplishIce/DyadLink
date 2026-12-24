"""Independent, default-off switches for preference learning and emotion.

Rendered in the sidebar by ``consent.render_consent_controls``.  Toggling a
switch is persisted atomically per token and immediately enforces its
retention contract:

* profile off  -> invalidate in-flight extraction/plans, keep stored prefs.
* emotion off  -> delete derived real/demo emotion events and cancel results.
* share off    -> bump the sharing epoch, so unfinished work from the old
                  period can never become shareable after re-consent.
* demo off     -> bump the demo epoch and delete the isolated demo namespace.
"""

from __future__ import annotations

import time
import uuid

import streamlit as st

from modules import session_store
from modules.browser_history import current_token
from modules.i18n import get_ui_language

_TEXT = {
    "zh-Hans": {
        "heading": "偏好与情绪（独立开关，默认关闭）",
        "profile": "偏好学习（只影响之后的新讯息）",
        "profile_help": "关闭后不再抽取偏好，也不再把偏好加入回复；已有偏好仍可在「我的偏好」管理和删除。",
        "emotion": "单轮情绪估计（实验性）",
        "emotion_help": "开启后只对之后被接受的本人讯息做估计。关闭会立即删除所有由此产生的情绪事件，抽屉清空。",
        "family": "家庭共享情绪近况",
        "family_help": "只读共享给同一账号的现有观察抽屉（尚无独立家属账号）。关闭立即隐藏；关闭期间产生的估计之后不会补显。",
        "demo": "情绪分析示范模式（只显示假数据）",
        "demo_help": "仅供演示：用确定性假适配器在隔离的示范区显示，明确标示非真实分析，永不进入家庭共享。",
    },
    "zh-Hant": {
        "heading": "偏好與情緒（獨立開關，預設關閉）",
        "profile": "偏好學習（只影響之後的新訊息）",
        "profile_help": "關閉後不再抽取偏好，也不再把偏好加入回覆；已有偏好仍可在「我的偏好」管理和刪除。",
        "emotion": "單輪情緒估計（實驗性）",
        "emotion_help": "開啟後只對之後被接受的本人訊息做估計。關閉會立即刪除所有由此產生的情緒事件，抽屜清空。",
        "family": "家庭共享情緒近況",
        "family_help": "只讀共享給同一帳號的現有觀察抽屜（尚無獨立家屬帳號）。關閉立即隱藏；關閉期間產生的估計之後不會補顯。",
        "demo": "情緒分析示範模式（只顯示假資料）",
        "demo_help": "僅供示範：用確定性假適配器在隔離的示範區顯示，明確標示非真實分析，永不進入家庭共享。",
    },
    "en": {
        "heading": "Preferences & emotion (independent, off by default)",
        "profile": "Preference learning (future messages only)",
        "profile_help": "When off, no new extraction and no preference block in replies. Existing preferences stay manageable in “My preferences”.",
        "emotion": "Per-turn emotion estimate (experimental)",
        "emotion_help": "When on, only later accepted own messages are assessed. Turning it off immediately deletes all derived emotion events; the drawer becomes empty.",
        "family": "Share emotion summary with family",
        "family_help": "Read-only inside the existing same-account observation drawer (no independent family accounts yet). Off hides immediately; estimates from the off period never appear later.",
        "demo": "Emotion analysis demo mode (fake data only)",
        "demo_help": "Demo only: deterministic fake adapters render in an isolated demo section, explicitly labelled as not real and never entering the family feed.",
    },
}


def _t(key: str) -> str:
    table = _TEXT.get(get_ui_language(), _TEXT["zh-Hans"])
    return table.get(key, _TEXT["zh-Hans"].get(key, key))


def _new_epoch() -> str:
    return uuid.uuid4().hex


def render_companion_controls() -> None:
    token = current_token()
    if not token:
        return
    settings = session_store.get_settings(token)
    with st.sidebar:
        st.markdown(f"**{_t('heading')}**")
        for key, label_key in (
            ("profile_enabled", "profile"),
            ("emotion_enabled", "emotion"),
            ("family_share_enabled", "family"),
        ):
            state_key = key
            if state_key not in st.session_state:
                st.session_state[state_key] = bool(settings.get(key, False))
            now_value = bool(st.session_state.get(state_key, False))
            new_value = st.toggle(
                _t(label_key),
                value=now_value,
                key=f"{key}_toggle",
                help=_t(f"{label_key}_help"),
            )
            if new_value == now_value:
                continue
            st.session_state[state_key] = new_value
            if key == "profile_enabled":
                session_store.update_settings(token, {"profile_enabled": new_value})
                # Cancel any in-flight extraction/backfill result.  Stored
                # preferences remain visible and manageable while off.
                st.session_state["profile_epoch"] = _new_epoch()
                st.session_state.pop("profile_backfill_done", None)
            elif key == "emotion_enabled":
                if new_value:
                    session_store.update_settings(token, {"emotion_enabled": True})
                else:
                    session_store.update_settings(token, {"emotion_enabled": False})
                    session_store.clear_emotion_data(token, include_demo=True)
                    st.session_state["emotion_demo_mode"] = False
                    # The demo widget may be unmounted/disabled in this rerun;
                    # drop its widget state so a later re-enable cannot restore
                    # a stale "demo on" value.
                    st.session_state.pop("emotion_demo_mode_toggle", None)
                    st.session_state["demo_epoch"] = _new_epoch()
                st.session_state["emotion_epoch"] = _new_epoch()
            elif key == "family_share_enabled":
                if new_value:
                    session_store.update_settings(
                        token,
                        {"family_share_enabled": True, "family_share_since": time.time()},
                    )
                else:
                    session_store.update_settings(
                        token,
                        {"family_share_enabled": False, "family_share_since": 0.0},
                    )
                # Any unfinished result from the previous authorization
                # period must be ignored, even if sharing is turned back on.
                st.session_state["share_epoch"] = _new_epoch()
            st.rerun()

        # Demo mode is session-only and requires the emotion branch to be on.
        emotion_on = bool(st.session_state.get("emotion_enabled", False))
        demo_now = bool(st.session_state.get("emotion_demo_mode", False))
        demo_new = st.toggle(
            _t("demo"),
            value=demo_now,
            key="emotion_demo_mode_toggle",
            help=_t("demo_help"),
            disabled=not emotion_on,
        ) if emotion_on else False
        if not emotion_on:
            st.session_state["emotion_demo_mode"] = False
        elif demo_new != demo_now:
            st.session_state["emotion_demo_mode"] = demo_new
            st.session_state["demo_epoch"] = _new_epoch()
            if not demo_new:
                session_store.clear_demo_data(token)
            st.rerun()
