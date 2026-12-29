from __future__ import annotations

from datetime import date, timedelta

import pytest

from modules import session_store, wellbeing
from modules.companion_controls import _TEXT as CONTROL_TEXT
from modules.i18n import _TEXT


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(session_store, "_STORE_PATH", tmp_path / "store.json")
    return tmp_path / "store.json"


def _entry(day: str, **updates) -> dict:
    value = {
        "date": day,
        "mood": 3,
        "energy": 3,
        "sleep": 3,
        "cough": 0,
        "saved_at": 1_900_000_000.0,
    }
    value.update(updates)
    return value


def _render_panel() -> None:
    from modules import wellbeing as wellbeing_module

    wellbeing_module.render_panel(token="wellbeing-ui")


def test_self_report_entries_are_bounded_numeric_only() -> None:
    clean = wellbeing.sanitize_entry(
        _entry("2026-07-19", mood=5, cough=2, note="private free text")
    )
    assert clean is not None
    assert set(clean) == {"date", "mood", "energy", "sleep", "cough", "saved_at"}
    assert wellbeing.sanitize_entry(_entry("not-a-date")) is None
    assert wellbeing.sanitize_entry(_entry("2026-07-19", mood=6)) is None
    assert wellbeing.sanitize_entry(_entry("2026-07-19", cough=True)) is None
    assert wellbeing.sanitize_entry(
        _entry((date.today() + timedelta(days=1)).isoformat())
    ) is None


def test_daily_upsert_and_clear_preserve_other_extras(store) -> None:
    token = "wellbeing-token"
    wellbeing.set_enabled(token, True)
    epoch = session_store.get_settings(token)[wellbeing.EPOCH_SETTING]
    session_store.save_extra(token, "memory_log", [{"text": "keep"}])
    assert wellbeing.save_checkin(
        token, _entry("2026-07-19", mood=2), expected_epoch=epoch
    )
    assert wellbeing.save_checkin(
        token, _entry("2026-07-19", mood=4), expected_epoch=epoch
    )
    assert len(wellbeing.get_checkins(token)) == 1
    assert wellbeing.get_checkins(token)[0]["mood"] == 4
    wellbeing.clear_checkins(token)
    assert wellbeing.get_checkins(token) == []
    assert session_store.get_extra(token, "memory_log") == [{"text": "keep"}]


def test_disabling_is_atomic_and_stale_checkins_cannot_return(store) -> None:
    token = "wellbeing-disable"
    wellbeing.set_enabled(token, True)
    old_epoch = session_store.get_settings(token)[wellbeing.EPOCH_SETTING]
    wellbeing.save_checkin(token, _entry("2026-07-19"), expected_epoch=old_epoch)
    session_store.update_settings(token, {"wellbeing_family_report_enabled": True})
    wellbeing.set_enabled(token, False)
    assert wellbeing.get_checkins(token) == []
    settings = session_store.get_settings(token)
    assert settings["wellbeing_checkin_enabled"] is False
    assert settings["wellbeing_family_report_enabled"] is False
    assert settings[wellbeing.EPOCH_SETTING] != old_epoch
    assert wellbeing.save_checkin(
        token,
        _entry("2026-07-19"),
        expected_epoch=old_epoch,
    ) is None
    assert wellbeing.get_checkins(token) == []


def test_observation_reset_removes_checkins_but_keeps_settings(store) -> None:
    token = "wellbeing-reset"
    wellbeing.set_enabled(token, True)
    old_epoch = session_store.get_settings(token)[wellbeing.EPOCH_SETTING]
    wellbeing.save_checkin(token, _entry("2026-07-19"), expected_epoch=old_epoch)
    session_store.clear_observational_data(token)
    assert wellbeing.get_checkins(token) == []
    assert session_store.get_settings(token)["wellbeing_checkin_enabled"] is True
    assert session_store.get_settings(token)[wellbeing.EPOCH_SETTING] != old_epoch
    assert wellbeing.save_checkin(
        token, _entry("2026-07-19"), expected_epoch=old_epoch
    ) is None


def test_checkin_ui_is_default_off_and_opt_in(store) -> None:
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.session_state.clear()
    app = AppTest.from_function(_render_panel).run()
    assert not app.slider
    assert not app.radio

    session_store.update_settings("wellbeing-ui", {"wellbeing_checkin_enabled": True})
    app = AppTest.from_function(_render_panel).run()
    assert len(app.slider) == 3
    assert len(app.radio) == 1
    st.session_state.clear()


def test_checkins_are_bounded_and_deduplicated_by_date(store) -> None:
    token = "wellbeing-limit"
    start = date(2026, 1, 1)
    entries = [
        _entry((start + timedelta(days=offset)).isoformat())
        for offset in range(100)
    ]
    session_store.save_extra(token, wellbeing.STORAGE_KEY, entries)
    saved = wellbeing.get_checkins(token)
    assert len(saved) == wellbeing.MAX_CHECKINS
    assert saved[0]["date"] == (start + timedelta(days=10)).isoformat()
    assert [entry["date"] for entry in saved] == sorted(
        entry["date"] for entry in saved
    )
    assert wellbeing.save_checkin("", _entry("2026-07-19")) is None


def test_weekly_report_requires_three_days_and_redacts_raw_content() -> None:
    entries = [
        _entry("2026-07-17", mood=2, energy=3, sleep=4, cough=1, note="private"),
        _entry("2026-07-18", mood=4, energy=2, sleep=5, cough=0),
        _entry("2026-07-19", mood=3, energy=5, sleep=3, cough=2),
    ]
    assert wellbeing.weekly_summary(entries[:2], today=date(2026, 7, 19)) is None
    summary = wellbeing.weekly_summary(
        entries,
        today=date(2026, 7, 19),
    )
    assert summary == {
        "start_date": "2026-07-13",
        "end_date": "2026-07-19",
        "days": 3,
        "mood": 3.0,
        "energy": 3.3,
        "sleep": 4.0,
        "cough_days": 2,
    }
    report = wellbeing.family_report_text(summary)
    assert "private" not in report
    assert "2026-07-13" in report and "2026-07-19" in report


def test_wellbeing_ui_strings_exist_in_all_languages() -> None:
    required = {
        "wellbeing_title",
        "wellbeing_copy",
        "wellbeing_mood",
        "wellbeing_energy",
        "wellbeing_sleep",
        "wellbeing_cough",
        "wellbeing_cough_none",
        "wellbeing_cough_some",
        "wellbeing_cough_often",
        "wellbeing_trend_title",
        "wellbeing_family_report_title",
        "wellbeing_family_report_period",
        "wellbeing_family_report_download",
        "personal_change_feedback_yes",
        "personal_change_feedback_no",
        "personal_change_feedback_ack",
        "family_portal_title",
        "family_portal_invite_button",
        "family_portal_redeem_button",
        "family_portal_revoke",
        "family_portal_safety_note",
    }
    for language, strings in _TEXT.items():
        assert required <= strings.keys(), language
    for language, strings in CONTROL_TEXT.items():
        assert {
            "wellbeing",
            "wellbeing_help",
            "wellbeing_family_report",
            "wellbeing_family_report_help",
            "family_account_share",
            "family_account_share_help",
        } <= strings.keys(), language
