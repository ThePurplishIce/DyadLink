from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from modules import i18n

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.real_default_language
def test_default_language_is_mandarin() -> None:
    assert i18n.DEFAULT_LANGUAGE == "zh-CN"
    assert i18n.LANGUAGE_IDS[0] == "zh-CN"
    assert next(iter(i18n.LANGUAGE_OPTIONS)) == "zh-CN"


@pytest.mark.real_default_language
def test_fresh_session_is_simplified_chinese() -> None:
    with patch("modules.deepseek_service.get_api_key", return_value=None):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=25)
        labels = [button.label for button in app.button]
        assert "同意并进入" in labels
        cloud_consent = next(
            c for c in app.checkbox if c.key == "consent_check_cloud_asr_v2"
        )
        assert cloud_consent.value is False
        next(c for c in app.checkbox if c.key == "consent_check_text").set_value(True).run(timeout=25)
        next(b for b in app.button if b.label == "同意并进入").click().run(
            timeout=25
        )
        assert not app.exception
        assert app.session_state["cloud_asr_consent"] is False
        selector = next(
            box for box in app.sidebar.selectbox if box.label == "语音与界面语言"
        )
        assert selector.value.startswith("简体中文")
        # The minimal home page: title question + topic card start button,
        # no instructional copy paragraphs.
        assert any("今天想聊些什么" in m.value for m in app.markdown)
        assert any(b.label == "聊这个" for b in app.button)
        assert not any("点下方语音" in m.value for m in app.markdown)
        sensor_toggle = next(
            toggle
            for toggle in app.sidebar.toggle
            if toggle.key == "sensor_consent_toggle"
        )
        sensor_toggle.set_value(True).run(timeout=25)
        assert app.session_state["sensor_consent"] is False
        assert any(
            button.key == "sensor_confirm_yes" for button in app.button
        )
        next(button for button in app.button if button.key == "sensor_confirm_yes").click().run(
            timeout=25
        )
        assert app.session_state["sensor_consent"] is True
