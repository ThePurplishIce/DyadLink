"""Read-only family-facing emotion feed rendered inside the observation drawer.

This is a *same-account* drawer view (the existing app has one account token).
Independent family accounts / roles / cross-device push are out of scope, so
this module never creates a new channel or exposes raw evidence.  It reads the
persisted event document fresh on each render and only asks
``emotion_assessment.family_visible_events`` what may be shown.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from modules import session_store
from modules.browser_history import current_token
from modules.emotion_assessment import (
    DEMO_NOTICE,
    FAMILY_DISCLAIMER,
    FAMILY_HEADING,
    SOURCE_TEXT,
    demo_events,
    describe_event_for_family,
    family_visible_events,
)
from modules.i18n import get_ui_language

_TEXT = {
    "zh-Hans": {
        "share_off": "家庭共享未开启，暂无共享内容。开启后只显示之后新产生、可供分享的估计。",
        "empty": "还没有可供分享的情绪近况。",
        "demo_heading": "情绪分析示范（仅本机预览）",
        "demo_explain": "下面是明确标示的示范假数据，由演示适配器产生，不是真实分析，也不会进入家庭共享情绪近况。",
        "demo_empty": "示范模式已开启；下一轮对话后将在此显示标记为示范的假数据。",
        "meta": "时间：{time} · 把握程度：{confidence} · 来源：{source}",
        "no_text": "无可用估计",
    },
    "zh-Hant": {
        "share_off": "家庭共享未開啟，暫無共享內容。開啟後只顯示之後新產生、可供分享的估計。",
        "empty": "還沒有可供分享的情緒近況。",
        "demo_heading": "情緒分析示範（僅本機預覽）",
        "demo_explain": "以下是明確標示的示範假資料，由演示適配器產生，不是真實分析，也不會進入家庭共享情緒近況。",
        "demo_empty": "示範模式已開啟；下一輪對話後將在此顯示標記為示範的假資料。",
        "meta": "時間：{time} · 把握程度：{confidence} · 來源：{source}",
        "no_text": "無可用估計",
    },
    "en": {
        "share_off": "Family sharing is off, so nothing is shown. When enabled, only new shareable estimates from that point are shown.",
        "empty": "No shareable emotion summary yet.",
        "demo_heading": "Emotion analysis demo (local preview only)",
        "demo_explain": "The rows below are explicitly labelled fake demo data from a demo adapter. They are not a real analysis and never enter the shared emotion feed.",
        "demo_empty": "Demo mode is on. A labelled fake row will appear here after the next turn.",
        "meta": "Time: {time} · Confidence: {confidence} · Source: {source}",
        "no_text": "No estimate available",
    },
}


def _t(key: str, **values: object) -> str:
    table = _TEXT.get(get_ui_language(), _TEXT["zh-Hans"])
    text = table.get(key, _TEXT["zh-Hans"].get(key, key))
    return text.format(**values) if values else text


def _format_time(timestamp: object) -> str:
    try:
        return datetime.fromtimestamp(float(timestamp)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return "--"


def _render_events(events: list[dict[str, object]]) -> None:
    for event in events:
        descriptor = describe_event_for_family(event)
        if descriptor is None:
            continue
        st.markdown(f"**{descriptor['label']}**")
        st.caption(
            _t(
                "meta",
                time=_format_time(event.get("created_at")),
                confidence=descriptor["confidence"],
                source=descriptor["source"],
            )
        )


def render_emotion_feed() -> None:
    """Render the real read-only feed and, if explicitly enabled, demo preview."""
    token = current_token()
    if not token:
        return
    record = session_store.get_record(token)
    settings = session_store.get_settings(token)
    if not settings.get("emotion_enabled"):
        # Disabled branch: drawers are empty (derived events were deleted).
        return

    st.markdown(f"#### {FAMILY_HEADING}")
    if not settings.get("family_share_enabled"):
        st.caption(_t("share_off"))
    else:
        events = family_visible_events(record, settings)
        if not events:
            st.caption(_t("empty"))
        else:
            _render_events(events)  # type: ignore[arg-type]
        st.caption(FAMILY_DISCLAIMER)

    if st.session_state.get("emotion_demo_mode"):
        st.markdown(f"#### {_t('demo_heading')}")
        st.warning(DEMO_NOTICE)
        st.caption(_t("demo_explain"))
        demo = demo_events(record)
        if demo:
            _render_events(demo)  # type: ignore[arg-type]
        else:
            st.caption(_t("demo_empty"))
