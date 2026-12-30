"""Family portal: inline login entry and read-only sharing page."""

from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("DYADLINK_STORE_DIR", str(tmp_path))
    yield tmp_path


def test_family_portal_offers_inline_login_when_signed_out(stores):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    with patch("modules.deepseek_service.get_api_key", return_value=None):
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py")
        ).run(timeout=30)
        next(c for c in app.checkbox if c.key == "consent_check_text").set_value(
            True
        ).run(timeout=30)
        next(
            b for b in app.button if b.key == "accept_external_processing"
        ).click().run(timeout=30)
        # navigate to the family page
        family_link = next(
            link for link in app.page_link if "family" in (link.label or "").lower()
            or "家" in (link.label or "")
        )
        family_link.click().run(timeout=30)
        # the inline form must be present with namespaced keys, alongside the
        # sidebar form — no duplicate-key crash
        assert not app.exception
        assert any(
            x.key == "auth_username_input_family" for x in app.text_input
        )
        assert any(
            x.key == "auth_username_input" for x in app.sidebar.text_input
        )
