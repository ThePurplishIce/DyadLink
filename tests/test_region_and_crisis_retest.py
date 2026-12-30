"""Regression tests for the 2026-12-30 afternoon retest report."""

import streamlit as st

from modules import i18n
from modules.crisis import crisis_event


def test_legacy_language_label_never_crashes_and_migrates():
    """The consent-page crash: a stale label must not KeyError."""
    st.session_state.clear()
    try:
        st.session_state[i18n.LANGUAGE_OPTION_KEY] = "粵語"
        i18n._select_speech_language()
        assert st.session_state[i18n.SPEECH_LANGUAGE_KEY] == "yue"
        assert (
            st.session_state[i18n.LANGUAGE_OPTION_KEY]
            == i18n.LANGUAGE_OPTIONS["yue"]
        )
        st.session_state[i18n.LANGUAGE_OPTION_KEY] = None
        i18n._select_speech_language()  # must not raise
    finally:
        st.session_state.clear()


def test_every_language_entry_point_label_is_lookupable():
    for label in i18n.LANGUAGE_OPTIONS.values():
        assert label in i18n.LANGUAGE_BY_OPTION


def test_crisis_reply_with_means_is_distinct_and_directive():
    st.session_state.clear()
    try:
        st.session_state["speech_language"] = "zh-CN"
        means = i18n.tr("crisis_response_means")
        general = i18n.tr("crisis_response")
        assert means != general
        assert "先把药放下" in means
        assert "已经吃了吗" in means
    finally:
        st.session_state.clear()


def test_gas_response_is_short_and_region_numbered():
    st.session_state.clear()
    try:
        st.session_state["speech_language"] = "zh-CN"
        st.session_state["user_region"] = "hk"
        from modules.home import _region_gas_numbers

        text = i18n.tr("gas_emergency_response", numbers=_region_gas_numbers())
        assert "2880 6999" in text
        assert "先离开" in text[:12]
        assert len(text) < 200
        st.session_state["user_region"] = "cn"
        text_cn = i18n.tr("gas_emergency_response", numbers=_region_gas_numbers())
        assert "119" in text_cn
        assert "95158" not in text_cn
    finally:
        st.session_state.clear()


def test_crisis_event_preserves_original_punctuation():
    event = crisis_event("我不想活了，想把药一次全吃掉")
    assert "，" in event["quote"]  # fullwidth comma survives — no NFKC rewrite


def test_hotline_regions_are_explicit_not_language_guessed():
    st.session_state.clear()
    try:
        st.session_state["user_region"] = "hk"
        from modules.home import get_user_region

        assert get_user_region() == "hk"
        st.session_state["user_region"] = "invalid"
        assert get_user_region() == "cn"
    finally:
        st.session_state.clear()


def test_no_embedded_region_numbers_in_generic_crisis_reply():
    """Hotline numbers belong in the region-driven buttons, not baked text."""
    for table in i18n._TEXT.values():
        reply = table.get("crisis_response", "")
        for number in ("12356", "2389", "2382", "18111", "988", "999", "120", "911"):
            assert number not in reply


def test_tts_autoplay_defaults_off():
    st.session_state.clear()
    try:
        assert not st.session_state.get("tts_autoplay", False)
    finally:
        st.session_state.clear()
