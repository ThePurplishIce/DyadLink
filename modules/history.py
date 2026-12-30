from __future__ import annotations

from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from modules.browser_history import (
    clear_browser_history,
    delete_browser_entry,
    get_browser_history,
    sync_browser_history,
)
from modules.i18n import tr
from modules.ui import render_brand

_USER_TIMEZONE = ZoneInfo("Asia/Hong_Kong")


def _group_by_date(
    entries: list[dict[str, object]],
) -> list[tuple[str, list[dict[str, object]]]]:
    groups: list[tuple[str, list[dict[str, object]]]] = []
    current_label: str | None = None
    for entry in entries:
        ts = entry.get("ts")
        if isinstance(ts, (int, float)) and ts > 0:
            label = datetime.fromtimestamp(ts, _USER_TIMEZONE).strftime("%Y-%m-%d")
        else:
            label = tr("history_undated")
        if label != current_label:
            groups.append((label, []))
            current_label = label
        groups[-1][1].append(entry)
    return groups


def main() -> None:
    sync_browser_history()
    render_brand(tr("history_brand"))

    st.markdown(
        f'<h1 class="page-title">{tr("history_title")}</h1>',
        unsafe_allow_html=True,
    )
    notice = st.session_state.pop("history_notice", None)
    if notice:
        st.success(notice)

    entries = get_browser_history()
    if not entries:
        st.info(tr("history_empty"))
    else:
        st.caption(tr("history_count", count=len(entries)))
        # Safety-related entries pin to the top of the diary — a family
        # member or the elder must never dig past older small talk to find
        # the one entry that matters most.
        from modules.crisis import detects_crisis

        safety_entries = [
            entry
            for entry in entries
            if entry.get("role") == "user" and detects_crisis(str(entry.get("content", "")))
        ]
        if safety_entries:
            with st.container(border=True):
                st.markdown(f"**{tr('history_safety_heading')}**")
                for entry in safety_entries[-5:]:
                    ts = entry.get("ts")
                    label = (
                        datetime.fromtimestamp(ts, _USER_TIMEZONE).strftime("%Y-%m-%d %H:%M")
                        if isinstance(ts, (int, float)) and ts > 0
                        else ""
                    )
                    quote_html = escape(str(entry.get("content", ""))[:300])
                    time_html = (
                        f"<br><small>{escape(label)}</small>" if label else ""
                    )
                    st.markdown(
                        f'<div class="crisis-card" style="margin:0.4rem 0;font-size:1.05rem">'
                        f"{quote_html}{time_html}</div>",
                        unsafe_allow_html=True,
                    )
        for date_label, day_entries in _group_by_date(entries):
            st.markdown(f"#### {date_label}")
            for entry in day_entries:
                ts = entry.get("ts")
                time_label = (
                    datetime.fromtimestamp(ts, _USER_TIMEZONE).strftime("%H:%M")
                    if isinstance(ts, (int, float)) and ts > 0
                    else ""
                )
                role_label = tr(
                    "history_you" if entry["role"] == "user" else "history_assistant"
                )
                text_col, del_col = st.columns([11, 1])
                with text_col:
                    st.markdown(
                        f'<div class="history-entry history-{entry["role"]}">'
                        f'<span class="history-meta">{escape(role_label)}'
                        f'{" · " + escape(time_label) if time_label else ""}</span>'
                        f'<span class="history-text">{escape(entry["content"])}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                mid = entry.get("mid")
                with del_col:
                    if mid and st.button(
                        "✕",
                        key=f"history_del_{mid}",
                        help=tr("history_delete_one"),
                    ):
                        st.session_state["history_delete_confirm_mid"] = str(mid)
                        st.rerun()
                if st.session_state.get("history_delete_confirm_mid") == str(mid):
                    st.warning(tr("history_delete_confirm_title"))
                    yes, no = st.columns(2)
                    with yes:
                        if st.button(
                            tr("history_delete_confirm_yes"),
                            key=f"history_del_yes_{mid}",
                        ):
                            delete_browser_entry(str(mid))
                            st.session_state.pop("history_delete_confirm_mid", None)
                            st.session_state["history_notice"] = tr(
                                "history_deleted_one"
                            )
                            st.rerun()
                    with no:
                        if st.button(
                            tr("history_delete_confirm_no"),
                            key=f"history_del_no_{mid}",
                        ):
                            st.session_state.pop("history_delete_confirm_mid", None)
                            st.rerun()

    st.caption(tr("history_storage_note"))

    if entries:
        lines = []
        for date_label, day_entries in _group_by_date(entries):
            lines.append(f"## {date_label}")
            for entry in day_entries:
                ts = entry.get("ts")
                time_label = (
                    datetime.fromtimestamp(ts, _USER_TIMEZONE).strftime("%H:%M")
                    if isinstance(ts, (int, float)) and ts > 0
                    else ""
                )
                role_label = tr(
                    "history_you" if entry["role"] == "user" else "history_assistant"
                )
                prefix = f"[{time_label}] " if time_label else ""
                lines.append(f"{prefix}{role_label}: {entry['content']}")
            lines.append("")
        st.download_button(
            tr("history_export"),
            data=chr(10).join(lines),
            file_name="dyadlink_history.txt",
            mime="text/plain",
            key="history_export_button",
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    if not st.session_state.get("history_confirm_clear"):
        if st.button(
            tr("history_clear"),
            key="history_clear_button",
            disabled=not entries,
        ):
            st.session_state["history_confirm_clear"] = True
            st.rerun()
    else:
        st.warning(tr("history_clear_confirm"))
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button(tr("history_clear_yes"), key="history_clear_yes", type="primary"):
                clear_browser_history()
                st.session_state.pop("history_confirm_clear", None)
                st.session_state["history_notice"] = tr("history_cleared")
                st.rerun()
        with cancel_col:
            if st.button(tr("history_clear_no"), key="history_clear_no"):
                st.session_state.pop("history_confirm_clear", None)
                st.rerun()


if __name__ == "__main__":
    main()
