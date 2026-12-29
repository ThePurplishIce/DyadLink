"""Optional, user-entered daily wellbeing notes (not an inference model)."""

from __future__ import annotations

import math
import time
from datetime import date, datetime, timedelta

import streamlit as st

from modules import session_store
from modules.browser_history import current_token
from modules.i18n import tr

STORAGE_KEY = "wellbeing_checkins"
ENABLED_SETTING = "wellbeing_checkin_enabled"
FAMILY_REPORT_SETTING = "wellbeing_family_report_enabled"
EPOCH_SETTING = "wellbeing_epoch"
MAX_CHECKINS = 90
_RANGES = {
    "mood": (1, 5),
    "energy": (1, 5),
    "sleep": (1, 5),
    "cough": (0, 2),
}


def sanitize_entry(value: object) -> dict[str, int | float | str] | None:
    """Keep only bounded numeric self-ratings and an ISO calendar date."""
    if not isinstance(value, dict):
        return None
    day = value.get("date")
    if not isinstance(day, str):
        return None
    try:
        parsed_day = date.fromisoformat(day)
        if parsed_day.isoformat() != day or parsed_day > date.today():
            return None
    except ValueError:
        return None

    clean: dict[str, int | float | str] = {"date": day}
    for key, (low, high) in _RANGES.items():
        number = value.get(key)
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(float(number))
            or int(number) != number
            or not low <= int(number) <= high
        ):
            return None
        clean[key] = int(number)

    saved_at = value.get("saved_at", time.time())
    if (
        isinstance(saved_at, bool)
        or not isinstance(saved_at, (int, float))
        or not math.isfinite(float(saved_at))
        or float(saved_at) <= 0
    ):
        saved_at = time.time()
    clean["saved_at"] = float(saved_at)
    return clean


def get_checkins(token: str) -> list[dict[str, int | float | str]]:
    raw = session_store.get_extra(token, STORAGE_KEY)
    if not isinstance(raw, list):
        return []
    by_day: dict[str, dict[str, int | float | str]] = {}
    for item in raw:
        clean = sanitize_entry(item)
        if clean:
            by_day[str(clean["date"])] = clean
    return [by_day[day] for day in sorted(by_day)[-MAX_CHECKINS:]]


def save_checkin(
    token: str, value: object, *, expected_epoch: str | None = None
) -> dict[str, int | float | str] | None:
    if not token or not expected_epoch:
        return None
    clean = sanitize_entry(value)
    if not clean:
        return None
    saved = False

    def apply(record: dict) -> None:
        nonlocal saved
        settings = record.get("settings")
        if (
            not isinstance(settings, dict)
            or not settings.get(ENABLED_SETTING)
            or settings.get(EPOCH_SETTING) != expected_epoch
        ):
            return
        extras = record.get("extras")
        if not isinstance(extras, dict):
            extras = {}
        raw = extras.get(STORAGE_KEY)
        by_day: dict[str, dict[str, int | float | str]] = {}
        for item in raw if isinstance(raw, list) else []:
            existing = sanitize_entry(item)
            if existing:
                by_day[str(existing["date"])] = existing
        by_day[str(clean["date"])] = clean
        extras[STORAGE_KEY] = [
            by_day[day] for day in sorted(by_day)[-MAX_CHECKINS:]
        ]
        record["extras"] = extras
        saved = True

    session_store.mutate_record(token, apply)
    return clean if saved else None


def clear_checkins(token: str) -> None:
    if not token:
        return

    def apply(record: dict) -> None:
        settings = record.get("settings")
        if isinstance(settings, dict) and settings.get(ENABLED_SETTING):
            settings[EPOCH_SETTING] = str(time.time_ns())
        extras = record.get("extras")
        if isinstance(extras, dict):
            extras.pop(STORAGE_KEY, None)
            if extras:
                record["extras"] = extras
            else:
                record.pop("extras", None)

    session_store.mutate_record(token, apply)


def set_enabled(token: str, enabled: bool) -> None:
    """Atomically change consent and remove records when the feature is off."""
    if not token:
        return

    def apply(record: dict) -> None:
        settings = record.get("settings")
        if not isinstance(settings, dict):
            settings = {}
        settings[ENABLED_SETTING] = bool(enabled)
        settings[EPOCH_SETTING] = str(time.time_ns())
        if not enabled:
            settings[FAMILY_REPORT_SETTING] = False
            settings["family_account_share_enabled"] = False
            extras = record.get("extras")
            if isinstance(extras, dict):
                extras.pop(STORAGE_KEY, None)
                if extras:
                    record["extras"] = extras
                else:
                    record.pop("extras", None)
        record["settings"] = settings

    session_store.mutate_record(token, apply)


def weekly_summary(
    entries: list[dict[str, int | float | str]], *, today: date | None = None
) -> dict[str, int | float | str] | None:
    """Return coarse aggregates for the last seven calendar days, if enough data."""
    end_day = today or date.today()
    start_day = end_day - timedelta(days=6)
    recent = []
    for item in entries:
        clean = sanitize_entry(item)
        if not clean:
            continue
        entry_day = date.fromisoformat(str(clean["date"]))
        if start_day <= entry_day <= end_day:
            recent.append(clean)
    if len(recent) < 3:
        return None
    return {
        "start_date": start_day.isoformat(),
        "end_date": end_day.isoformat(),
        "days": len(recent),
        "mood": round(sum(int(item["mood"]) for item in recent) / len(recent), 1),
        "energy": round(
            sum(int(item["energy"]) for item in recent) / len(recent), 1
        ),
        "sleep": round(sum(int(item["sleep"]) for item in recent) / len(recent), 1),
        "cough_days": sum(int(item["cough"]) > 0 for item in recent),
    }


def family_report_text(summary: dict[str, int | float | str]) -> str:
    """Format a manually downloadable report containing only coarse self-reports."""
    return "\n".join(
        (
            f"# {tr('wellbeing_family_report_title')}",
            tr("wellbeing_family_report_disclaimer"),
            tr(
                "wellbeing_family_report_period",
                start=summary["start_date"],
                end=summary["end_date"],
            ),
            tr("wellbeing_family_report_days", count=summary["days"]),
            tr("wellbeing_family_report_mood", value=summary["mood"]),
            tr("wellbeing_family_report_energy", value=summary["energy"]),
            tr("wellbeing_family_report_sleep", value=summary["sleep"]),
            tr(
                "wellbeing_family_report_cough",
                count=summary["cough_days"],
                days=summary["days"],
            ),
        )
    )


def render_panel(*, token: str | None = None, enabled: bool | None = None) -> None:
    """Render a small self-report form and personal-only descriptive charts."""
    token = token or current_token()
    is_enabled = (
        bool(session_store.get_settings(token).get(ENABLED_SETTING))
        if enabled is None
        else enabled
    )
    if not token or not is_enabled:
        st.session_state.pop("wellbeing_delete_pending", None)
        return
    settings = session_store.get_settings(token)
    if not settings.get(EPOCH_SETTING):
        set_enabled(token, True)
        settings = session_store.get_settings(token)
    expected_epoch = str(settings.get(EPOCH_SETTING) or "")

    st.markdown(f"**{tr('wellbeing_title')}**")
    st.caption(tr("wellbeing_copy"))
    today = date.today().isoformat()
    entries = get_checkins(token)
    today_entry = next((item for item in entries if item["date"] == today), {})

    with st.form("wellbeing_checkin_form"):
        mood, energy, sleep = st.columns(3, gap="small")
        with mood:
            mood_value = st.slider(
                tr("wellbeing_mood"),
                min_value=1,
                max_value=5,
                value=int(today_entry.get("mood", 3)),
                help=tr("wellbeing_mood_help"),
                key="wellbeing_mood",
            )
        with energy:
            energy_value = st.slider(
                tr("wellbeing_energy"),
                min_value=1,
                max_value=5,
                value=int(today_entry.get("energy", 3)),
                help=tr("wellbeing_energy_help"),
                key="wellbeing_energy",
            )
        with sleep:
            sleep_value = st.slider(
                tr("wellbeing_sleep"),
                min_value=1,
                max_value=5,
                value=int(today_entry.get("sleep", 3)),
                help=tr("wellbeing_sleep_help"),
                key="wellbeing_sleep",
            )
        cough_value = st.radio(
            tr("wellbeing_cough"),
            options=(0, 1, 2),
            index=int(today_entry.get("cough", 0)),
            format_func=lambda value: tr(
                ("wellbeing_cough_none", "wellbeing_cough_some", "wellbeing_cough_often")[
                    value
                ]
            ),
            horizontal=True,
            key="wellbeing_cough",
        )
        submitted = st.form_submit_button(
            tr("wellbeing_submit"),
            type="primary",
            width="stretch",
        )

    if submitted:
        saved = save_checkin(
            token,
            {
                "date": today,
                "mood": mood_value,
                "energy": energy_value,
                "sleep": sleep_value,
                "cough": cough_value,
                "saved_at": time.time(),
            },
            expected_epoch=expected_epoch,
        )
        if saved:
            st.success(tr("wellbeing_saved"))
            entries = get_checkins(token)

    if not entries:
        st.caption(tr("wellbeing_empty"))
        return

    st.caption(tr("wellbeing_records_count", count=len(entries)))
    cough_labels = (
        "wellbeing_cough_none",
        "wellbeing_cough_some",
        "wellbeing_cough_often",
    )
    for item in reversed(entries[-7:]):
        st.caption(
            tr(
                "wellbeing_entry_summary",
                date=item["date"],
                mood=item["mood"],
                energy=item["energy"],
                sleep=item["sleep"],
                cough=tr(cough_labels[int(item["cough"])]),
            )
        )
    if len(entries) >= 3:
        import plotly.graph_objects as go

        recent = entries[-30:]
        dates = [datetime.fromisoformat(str(item["date"])) for item in recent]
        figure = go.Figure()
        for key in ("mood", "energy", "sleep"):
            figure.add_scatter(
                x=dates,
                y=[int(item[key]) for item in recent],
                mode="lines+markers",
                name=tr(f"wellbeing_{key}"),
            )
        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=220,
            margin=dict(l=10, r=10, t=12, b=10),
            yaxis=dict(range=[1, 5], dtick=1, title=None),
            xaxis=dict(title=None, tickangle=-25, tickfont=dict(size=10)),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.markdown(f"**{tr('wellbeing_trend_title')}**")
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        cough_figure = go.Figure(
            go.Scatter(
                x=dates,
                y=[int(item["cough"]) for item in recent],
                mode="lines+markers",
                name=tr("wellbeing_cough"),
                line=dict(color="#c16a37", width=2.4),
                marker=dict(size=6, color="#c16a37"),
            )
        )
        cough_figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=170,
            margin=dict(l=10, r=10, t=12, b=10),
            showlegend=False,
            yaxis=dict(
                range=[0, 2],
                tickvals=[0, 1, 2],
                ticktext=[tr(key) for key in cough_labels],
                title=None,
            ),
            xaxis=dict(title=None, tickangle=-25, tickfont=dict(size=10)),
        )
        st.markdown(f"**{tr('wellbeing_cough_trend')}**")
        st.plotly_chart(
            cough_figure,
            width="stretch",
            config={"displayModeBar": False},
        )
    else:
        st.caption(tr("wellbeing_trend_wait"))

    if session_store.get_settings(token).get("wellbeing_family_report_enabled"):
        summary = weekly_summary(entries)
        if summary is None:
            st.caption(tr("wellbeing_family_report_wait"))
        else:
            report = family_report_text(summary)
            st.markdown(f"**{tr('wellbeing_family_report_title')}**")
            st.caption(tr("wellbeing_family_report_copy"))
            st.download_button(
                tr("wellbeing_family_report_download"),
                data=report,
                file_name=f"dyadlink-wellbeing-week-{summary['end_date']}.md",
                mime="text/markdown",
                width="stretch",
            )

    if not st.session_state.get("wellbeing_delete_pending"):
        if st.button(
            tr("wellbeing_delete"),
            key="wellbeing_delete",
            width="stretch",
        ):
            st.session_state["wellbeing_delete_pending"] = True
            st.rerun()
    else:
        st.warning(tr("wellbeing_delete_confirm"))
        confirm, cancel = st.columns(2, gap="small")
        with confirm:
            if st.button(
                tr("wellbeing_delete_yes"),
                key="wellbeing_delete_yes",
                type="primary",
                width="stretch",
            ):
                clear_checkins(token)
                st.session_state.pop("wellbeing_delete_pending", None)
                for key in (
                    "wellbeing_mood",
                    "wellbeing_energy",
                    "wellbeing_sleep",
                    "wellbeing_cough",
                ):
                    st.session_state.pop(key, None)
                st.rerun()
        with cancel:
            if st.button(
                tr("wellbeing_cancel"),
                key="wellbeing_delete_cancel",
                width="stretch",
            ):
                st.session_state.pop("wellbeing_delete_pending", None)
                st.rerun()
