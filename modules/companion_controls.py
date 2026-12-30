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

from modules import auth, session_store, wellbeing
from modules.browser_history import current_token
from modules.i18n import get_ui_language
from modules.ui import toggle_with_help

_TEXT = {
    "zh-Hans": {
        "heading": "偏好、情绪与自我记录",
        "profile": "偏好学习",
        "profile_help": "关闭后不再抽取偏好，也不再把偏好加入回复；已有偏好仍可在「我的偏好」管理和删除。",
        "emotion": "单轮情绪估计",
        "emotion_help": "开启后只对之后被接受的本人讯息做估计。关闭会立即删除所有由此产生的情绪事件，抽屉清空。",
        "family": "家庭共享情绪近况",
        "family_help": "此开关只控制同一账号观察抽屉里的实验性情绪摘要；独立家属账号不会看到这些估计。关闭后隐藏，关闭期间的估计不会补显。",
        "family_account_share": "允许独立家属账号查看周报",
        "family_account_share_help": "默认关闭。需要登录账号并开启每日自述；开启后可通过一次性邀请，把最近 7 天的自述汇总只读分享给家属账号。不会分享聊天、音视频或原始记录；关闭会立即撤销全部家属访问。",
        "demo": "情绪分析示范模式",
        "demo_help": "仅供演示：用确定性假适配器在隔离的示范区显示，明确标示非真实分析，永不进入家庭共享。",
        "change": "个人变化提示",
        "change_help": "默认关闭。开启后，只在语音未明显削波且有足够周期性、脸部覆盖/角度/光照达标，并且声音与面部动作都明显不同于本人历史时，才给一个可选关怀提示；不判断情绪或疾病。逐轮汇总只用于本轮比较，不写入聊天记录；不上传视频。关闭后停止后续提示，已提交的请求可能已在处理中。",
        "wellbeing": "每日自我近况记录",
        "wellbeing_help": "默认关闭。开启后只保存你选择的心情、精力、睡眠和咳嗽频次数字到伴知记录中，不进聊天、不发送给 AI。关闭时会删除这些记录；也可在观察面板中删除。",
        "wellbeing_family_report": "允许生成家庭周报",
        "wellbeing_family_report_help": "默认关闭。开启后可在本机下载最近 7 天的自述均值和咳嗽记录天数；不自动发送、不包含原始对话/音视频，也不是医疗结论。需要至少 3 天记录。",
        "dev_section": "开发者选项",
        "devmode": "开发者分析画面",
        "slowspeech": "慢慢说模式",
        "slowspeech_help": "开启后，说话中间停顿更久也不会被打断：等待静音的时间从 1.5 秒延长到 2.4 秒。适合想词需要更长时间的情况。",
        "devmode_help": "默认关闭。只控制是否显示开发者叠加画面（面部网格点位、头部姿态、眨眼微笑等实时指标、推理帧率、面部动作单元名称），不影响分析本身：表情分析是陪伴功能的一部分，始终在本机进行、不上传视频。这些是表情线索，不是情绪或健康判断。",
    },
    "zh-Hant": {
        "heading": "偏好、情緒與自我記錄",
        "profile": "偏好學習",
        "profile_help": "關閉後不再抽取偏好，也不再把偏好加入回覆；已有偏好仍可在「我的偏好」管理和刪除。",
        "emotion": "單輪情緒估計",
        "emotion_help": "開啟後只對之後被接受的本人訊息做估計。關閉會立即刪除所有由此產生的情緒事件，抽屜清空。",
        "family": "家庭共享情緒近況",
        "family_help": "此開關只控制同一帳號觀察抽屜裡的實驗性情緒摘要；獨立家屬帳號不會看到這些估計。關閉後隱藏，關閉期間的估計不會補顯。",
        "family_account_share": "允許獨立家屬帳號查看週報",
        "family_account_share_help": "預設關閉。需要登入帳號並開啟每日自述；開啟後可透過一次性邀請，把最近 7 天的自述摘要唯讀分享給家屬帳號。不會分享聊天、音視頻或原始記錄；關閉會立即撤銷全部家屬存取。",
        "demo": "情緒分析示範模式",
        "demo_help": "僅供示範：用確定性假適配器在隔離的示範區顯示，明確標示非真實分析，永不進入家庭共享。",
        "change": "個人變化提示",
        "change_help": "預設關閉。開啟後，只在語音沒有明顯削波且有足夠週期性、臉部覆蓋/角度/光線達標，並且聲音與面部動作都明顯不同於本人歷史時，才給一個可選關懷提示；不判斷情緒或疾病。逐輪彙總只用於本輪比較，不寫入聊天記錄；不會上傳影片。關閉後停止後續提示，已提交的請求可能已在處理中。",
        "wellbeing": "每日自我近況記錄",
        "wellbeing_help": "預設關閉。開啟後只保存你選擇的心情、精力、睡眠和咳嗽頻次數字到伴知記錄中，不進聊天、不傳給 AI。關閉時會刪除這些記錄；也可在觀察面板中刪除。",
        "wellbeing_family_report": "允許產生家庭週報",
        "wellbeing_family_report_help": "預設關閉。開啟後可在本機下載最近 7 天的自述平均值與咳嗽記錄天數；不會自動傳送、不含原始對話/音影片，也不是醫療結論。至少需要 3 天記錄。",
        "dev_section": "開發者選項",
        "devmode": "開發者分析畫面",
        "slowspeech": "慢慢說模式",
        "slowspeech_help": "開啟後，說話中間停頓更久也不會被打斷：等待靜音的時間從 1.5 秒延長到 2.4 秒。適合想詞需要更長時間的情況。",
        "devmode_help": "預設關閉。只控制是否顯示開發者疊加畫面（面部網格點位、頭部姿態、眨眼微笑等實時指標、推理幀率、面部動作單元名稱），不影響分析本身：表情分析是陪伴功能的一部分，始終在本機進行、不上傳影片。這些是表情線索，不是情緒或健康判斷。",
    },
    "en": {
        "heading": "Preferences, emotion & self-report",
        "profile": "Preference learning",
        "profile_help": "When off, no new extraction and no preference block in replies. Existing preferences stay manageable in “My preferences”.",
        "emotion": "Per-turn emotion estimate",
        "emotion_help": "When on, only later accepted own messages are assessed. Turning it off immediately deletes all derived emotion events; the drawer becomes empty.",
        "family": "Share emotion summary with family",
        "family_help": "This switch controls experimental emotion summaries in the same-account observation drawer only; separate family accounts do not see these estimates. Turning it off hides them, and estimates from the off period never appear later.",
        "family_account_share": "Allow family account access to weekly summary",
        "family_account_share_help": "Off by default. Requires sign-in and daily self-reporting. A one-time invite gives a family account read-only access to the last 7 days of self-reported aggregates only—not chat, media, or raw records. Turning this off revokes all family access immediately.",
        "demo": "Emotion analysis demo mode",
        "demo_help": "Demo only: deterministic fake adapters render in an isolated demo section, explicitly labelled as not real and never entering the family feed.",
        "change": "Personal change cue",
        "change_help": "Off by default. A cue is considered only when audio is not materially clipped and has enough periodicity, face coverage/angle/light pass quality gates, and both voice and facial movement differ from this person's own history. It does not identify emotion or illness. Per-turn summaries are not added to chat history; video is never sent. Turning it off stops future cues; an already submitted request may still be processing.",
        "wellbeing": "Daily self-reported check-in",
        "wellbeing_help": "Off by default. When enabled, only your selected numeric ratings for mood, energy, sleep and cough frequency are saved with your DyadLink record; they are not added to chat or sent to AI. Turning it off deletes these records; you can also delete them from the observation panel.",
        "wellbeing_family_report": "Allow a family weekly report",
        "wellbeing_family_report_help": "Off by default. When enabled, you can download a local summary of the last 7 days' self-reported averages and cough-report days. It is never sent automatically, contains no raw chat/audio/video, and is not a medical conclusion. At least 3 days are needed.",
        "dev_section": "Developer options",
        "devmode": "Developer analysis overlay",
        "slowspeech": "Slow speech mode",
        "slowspeech_help": "When on, longer mid-sentence pauses will not cut you off: the silence wait extends from 1.5 to 2.4 seconds. Helpful when finding words takes longer.",
        "devmode_help": "Off by default. This only controls the developer overlay display (face-mesh points, live head pose, blink/smile meters, inference rate, dominant action units) — it does not start or stop analysis: expression analysis is part of the companion function, always runs on this device, and video is never uploaded. These are expression cues, not emotion or health judgements.",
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
    account = auth.current_account()
    settings = session_store.get_settings(token)
    with st.sidebar:
        st.markdown(f"**{_t('heading')}**")
        for key, label_key in (
            ("profile_enabled", "profile"),
            ("emotion_enabled", "emotion"),
            ("family_share_enabled", "family"),
            ("family_account_share_enabled", "family_account_share"),
            ("personal_change_enabled", "change"),
            ("wellbeing_checkin_enabled", "wellbeing"),
            ("wellbeing_family_report_enabled", "wellbeing_family_report"),
            ("slow_speech_enabled", "slowspeech"),
        ):
            state_key = key
            if state_key not in st.session_state:
                st.session_state[state_key] = bool(settings.get(key, False))
            if (
                key == "wellbeing_family_report_enabled"
                and not st.session_state.get("wellbeing_checkin_enabled", False)
            ):
                st.session_state[state_key] = False
                if settings.get(key):
                    session_store.update_settings(token, {key: False})
            if key == "family_account_share_enabled" and not (
                account
                and st.session_state.get(
                    "wellbeing_checkin_enabled",
                    settings.get("wellbeing_checkin_enabled", False),
                )
            ):
                st.session_state[state_key] = False
                st.session_state.pop(f"{key}_toggle", None)
                if settings.get(key):
                    session_store.update_settings(token, {key: False})
                    if account:
                        auth.revoke_all_family_shares(account["username_key"])
            now_value = bool(st.session_state.get(state_key, False))
            new_value = toggle_with_help(
                _t(label_key),
                value=now_value,
                key=f"{key}_toggle",
                help_text=_t(f"{label_key}_help"),
                disabled=(
                    key == "wellbeing_family_report_enabled"
                    and not bool(
                        st.session_state.get("wellbeing_checkin_enabled", False)
                    )
                    or key == "family_account_share_enabled"
                    and not bool(
                        account
                        and st.session_state.get(
                            "wellbeing_checkin_enabled",
                            settings.get("wellbeing_checkin_enabled", False),
                        )
                    )
                ),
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
            elif key == "personal_change_enabled":
                session_store.update_settings(token, {"personal_change_enabled": new_value})
                st.session_state["personal_change_epoch"] = _new_epoch()
                if not new_value:
                    st.session_state.pop("personal_change_notice", None)
                    st.session_state.pop("personal_change_feedback", None)
            elif key == "wellbeing_checkin_enabled":
                if not new_value:
                    st.session_state["wellbeing_family_report_enabled"] = False
                    st.session_state.pop("wellbeing_family_report_enabled_toggle", None)
                    st.session_state["family_account_share_enabled"] = False
                    st.session_state.pop("family_account_share_enabled_toggle", None)
                    st.session_state.pop("family_invite_code", None)
                    if account:
                        auth.revoke_all_family_shares(account["username_key"])
                    for widget_key in (
                        "wellbeing_mood",
                        "wellbeing_energy",
                        "wellbeing_sleep",
                        "wellbeing_cough",
                        "wellbeing_delete_pending",
                    ):
                        st.session_state.pop(widget_key, None)
                wellbeing.set_enabled(token, new_value)
            elif key == "family_account_share_enabled":
                session_store.update_settings(
                    token,
                    {"family_account_share_enabled": new_value},
                )
                if account:
                    auth.revoke_all_family_shares(account["username_key"])
                if not new_value:
                    st.session_state.pop("family_invite_code", None)
            elif key == "wellbeing_family_report_enabled":
                session_store.update_settings(
                    token,
                    {"wellbeing_family_report_enabled": new_value},
                )
            elif key == "slow_speech_enabled":
                session_store.update_settings(
                    token,
                    {"slow_speech_enabled": new_value},
                )
            elif key == "vision_dev_mode_enabled":
                # Pure display preference — no data is created or deleted.
                session_store.update_settings(
                    token,
                    {"vision_dev_mode_enabled": new_value},
                )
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

        # Developer tooling lives in a collapsed section at the bottom: it is
        # meaningless to elders and must not crowd the consent-relevant
        # switches above it.
        with st.expander(_t("dev_section"), expanded=False):
            if "vision_dev_mode_enabled" not in st.session_state:
                st.session_state["vision_dev_mode_enabled"] = bool(
                    settings.get("vision_dev_mode_enabled", False)
                )
            dev_now = bool(st.session_state.get("vision_dev_mode_enabled", False))
            dev_new = toggle_with_help(
                _t("devmode"),
                value=dev_now,
                key="vision_dev_mode_enabled_toggle",
                help_text=_t("devmode_help"),
            )
            if dev_new != dev_now:
                st.session_state["vision_dev_mode_enabled"] = dev_new
                session_store.update_settings(
                    token, {"vision_dev_mode_enabled": dev_new}
                )
                st.rerun()
