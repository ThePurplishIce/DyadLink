import hashlib
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from modules import auth, session_store


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(session_store, "_STORE_PATH", tmp_path / "store.json")
    monkeypatch.setattr(auth, "_AUTH_PATH", tmp_path / "auth.sqlite3")
    return tmp_path


def test_create_and_verify_account_without_storing_plaintext(stores):
    account = auth.create_account("Test_User", "password123")
    assert account["username_key"] == "test_user"
    assert auth.verify_account("test_user", "password123")["display_name"] == "Test_User"
    assert auth.verify_account("test_user", "wrong-password") is None

    conn = sqlite3.connect(str(stores / "auth.sqlite3"))
    try:
        row = conn.execute(
            "SELECT password_hash, salt, iterations FROM users WHERE username_key = ?",
            ("test_user",),
        ).fetchone()
    finally:
        conn.close()
    assert row and "password123" not in row[0]
    assert len(row[0]) == 64  # hex SHA-256 digest
    assert int(row[2]) >= 200_000


def test_duplicate_weak_and_invalid_usernames_are_rejected(stores):
    auth.create_account("person@example.com", "password123")
    with pytest.raises(auth.AuthError) as duplicate:
        auth.create_account("PERSON@example.com", "password123")
    assert duplicate.value.code == "auth_error_exists"
    with pytest.raises(auth.AuthError) as weak:
        auth.create_account("another", "short")
    assert weak.value.code == "auth_error_weak"
    with pytest.raises(auth.AuthError) as invalid:
        auth.create_account("has space", "password123")
    assert invalid.value.code == "auth_error_username"


def test_first_bind_uses_current_token_and_marks_it_primary(stores, monkeypatch):
    account = auth.create_account("bound-user", "password123")
    adopted = []
    monkeypatch.setattr(auth, "ensure_token", lambda: "anon-token")
    monkeypatch.setattr(auth, "adopt_token", lambda token: adopted.append(token))

    result = auth.bind_account_to_current_token(account)
    assert result["primary_token"] == "anon-token"
    assert result["switched"] is False
    assert adopted == []
    assert auth.account_for_token("anon-token")["username_key"] == "bound-user"
    assert auth.verify_account("bound-user", "password123")["primary_token"] == "anon-token"


def test_login_merges_anonymous_record_into_canonical_token(stores, monkeypatch):
    account = auth.create_account("restore-user", "password123")
    auth._set_primary_token(account["username_key"], "canonical-token")
    auth.bind_token(account["username_key"], "canonical-token")

    session_store.save_messages(
        "canonical-token",
        [{"mid": "old", "ts": 1.0, "role": "user", "content": "old"}],
    )
    session_store.save_messages(
        "anon-token",
        [{"mid": "new", "ts": 2.0, "role": "user", "content": "new"}],
    )
    session_store.save_captures(
        "anon-token",
        [{"capture_id": "cap-new", "captured_at": 2.0, "duration_s": 3}],
    )
    session_store.append_feature_sample("anon-token", {"ts": 2.0, "pause_per_min": 4.0})
    session_store.save_extra(
        "anon-token", "memory_log", [{"id": "note-new", "created_at": 2.0}]
    )
    session_store.save_extra(
        "canonical-token",
        "informant_report",
        {"generated_at": 1.0, "summary": "old report"},
    )
    session_store.save_extra(
        "anon-token",
        "informant_report",
        {"generated_at": 2.0, "summary": "new report"},
    )
    session_store.save_extra(
        "anon-token",
        "wellbeing_checkins",
        [
            {"date": "2026-07-18", "mood": 2},
            {"date": "2026-07-19", "mood": 3},
        ],
    )
    session_store.save_extra(
        "canonical-token",
        "wellbeing_checkins",
        [
            {"date": "2026-07-18", "mood": 4},
            {"date": "2026-07-20", "mood": 5},
        ],
    )
    session_store.update_settings(
        "canonical-token",
        {"wellbeing_checkin_enabled": True},
    )

    adopted = []
    monkeypatch.setattr(auth, "ensure_token", lambda: "anon-token")
    monkeypatch.setattr(auth, "adopt_token", lambda token: adopted.append(token))
    account["primary_token"] = "canonical-token"
    result = auth.bind_account_to_current_token(account)

    assert result["merged"] is True
    assert result["switched"] is True
    assert adopted == ["canonical-token"]
    assert session_store.get_record("anon-token") == {}
    record = session_store.get_record("canonical-token")
    assert [m["mid"] for m in record["messages"]] == ["old", "new"]
    assert record["captures"][0]["capture_id"] == "cap-new"
    assert record["feature_samples"][0]["pause_per_min"] == 4.0
    assert record["extras"]["memory_log"][0]["id"] == "note-new"
    assert record["extras"]["informant_report"]["summary"] == "new report"
    checkins = record["extras"]["wellbeing_checkins"]
    assert [item["date"] for item in checkins] == [
        "2026-07-18",
        "2026-07-19",
        "2026-07-20",
    ]
    assert checkins[0]["mood"] == 4
    assert auth.account_for_token("anon-token")["username_key"] == "restore-user"


def test_account_merge_drops_checkins_when_target_opted_out(stores):
    session_store.save_extra(
        "source-token",
        "wellbeing_checkins",
        [{"date": "2026-07-19", "mood": 3, "energy": 3, "sleep": 3, "cough": 0}],
    )
    session_store.save_extra(
        "target-token",
        "wellbeing_checkins",
        [{"date": "2026-07-18", "mood": 4, "energy": 4, "sleep": 4, "cough": 0}],
    )
    session_store.update_settings(
        "target-token",
        {
            "wellbeing_checkin_enabled": False,
            "wellbeing_family_report_enabled": True,
        },
    )
    assert session_store.merge_records("source-token", "target-token")
    record = session_store.get_record("target-token")
    assert "wellbeing_checkins" not in record.get("extras", {})
    assert record["settings"]["wellbeing_family_report_enabled"] is False


def test_family_invite_shares_only_weekly_summary_and_can_be_revoked(stores):
    owner = auth.create_account("elder-owner", "password123")
    viewer = auth.create_account("family-viewer", "password123")
    owner_token = "elder-owner-token"
    auth._set_primary_token(owner["username_key"], owner_token)
    session_store.update_settings(
        owner_token,
        {
            "family_account_share_enabled": True,
            "wellbeing_checkin_enabled": True,
        },
    )
    today = date.today()
    session_store.save_extra(
        owner_token,
        "wellbeing_checkins",
        [
            {
                "date": (today - timedelta(days=offset)).isoformat(),
                "mood": 4,
                "energy": 3,
                "sleep": 4,
                "cough": 1,
            }
            for offset in (0, 1, 2)
        ],
    )

    code = auth.create_family_invite(owner["username_key"])
    assert code
    conn = sqlite3.connect(str(stores / "auth.sqlite3"))
    try:
        saved_invite_hash = conn.execute(
            "SELECT code_hash FROM family_invites"
        ).fetchone()[0]
    finally:
        conn.close()
    assert saved_invite_hash == hashlib.sha256(code.encode("utf-8")).hexdigest()
    assert saved_invite_hash != code
    assert auth.redeem_family_invite(owner["username_key"], code) is None
    accepted = auth.redeem_family_invite(viewer["username_key"], code)
    assert accepted["username_key"] == owner["username_key"]
    assert auth.redeem_family_invite(viewer["username_key"], code) is None
    assert auth.family_shared_owners(viewer["username_key"])[0]["username_key"] == owner[
        "username_key"
    ]
    summary = auth.shared_family_summary(
        viewer["username_key"],
        owner["username_key"],
    )
    assert summary["summary"]["days"] == 3
    assert set(summary) == {"display_name", "summary"}

    auth.revoke_family_share(owner["username_key"], viewer["username_key"])
    assert auth.family_shared_owners(viewer["username_key"]) == []
    assert (
        auth.shared_family_summary(
            viewer["username_key"],
            owner["username_key"],
        )
        is None
    )


def test_family_invites_expire_and_owner_opt_out_blocks_redemption(stores):
    owner = auth.create_account("invite-owner", "password123")
    viewer = auth.create_account("invite-viewer", "password123")
    owner_token = "invite-owner-token"
    auth._set_primary_token(owner["username_key"], owner_token)
    session_store.update_settings(
        owner_token,
        {
            "family_account_share_enabled": True,
            "wellbeing_checkin_enabled": True,
        },
    )
    expired_code = auth.create_family_invite(owner["username_key"])
    digest = hashlib.sha256(expired_code.encode("utf-8")).hexdigest()
    conn = sqlite3.connect(str(stores / "auth.sqlite3"))
    try:
        conn.execute(
            "UPDATE family_invites SET expires_at = 0 WHERE code_hash = ?",
            (digest,),
        )
        conn.commit()
    finally:
        conn.close()
    assert auth.redeem_family_invite(viewer["username_key"], expired_code) is None

    code = auth.create_family_invite(owner["username_key"])
    session_store.update_settings(owner_token, {"family_account_share_enabled": False})
    assert auth.redeem_family_invite(viewer["username_key"], code) is None
    assert auth.family_shared_owners(viewer["username_key"]) == []


def test_family_access_does_not_return_after_owner_opt_out(stores):
    owner = auth.create_account("revoke-owner", "password123")
    viewer = auth.create_account("revoke-viewer", "password123")
    owner_token = "revoke-owner-token"
    auth._set_primary_token(owner["username_key"], owner_token)
    session_store.update_settings(
        owner_token,
        {
            "family_account_share_enabled": True,
            "wellbeing_checkin_enabled": True,
        },
    )
    code = auth.create_family_invite(owner["username_key"])
    assert auth.redeem_family_invite(viewer["username_key"], code)

    session_store.update_settings(owner_token, {"family_account_share_enabled": False})
    assert auth.family_shared_owners(viewer["username_key"]) == []
    assert auth.family_share_viewers(owner["username_key"]) == []

    session_store.update_settings(owner_token, {"family_account_share_enabled": True})
    assert auth.family_shared_owners(viewer["username_key"]) == []


def test_family_portal_requires_a_separate_account():
    def render_family_page():
        from modules import auth as auth_module
        from modules import family_portal as family_portal_module

        auth_module.current_account = lambda: None
        family_portal_module.run()

    app = AppTest.from_function(render_family_page).run()
    assert not app.exception
    assert app.info


def test_token_bound_to_another_account_is_never_merged_or_stolen(stores, monkeypatch):
    account_a = auth.create_account("account-a", "password123")
    account_b = auth.create_account("account-b", "password123")
    auth._set_primary_token(account_a["username_key"], "token-a")
    auth._set_primary_token(account_b["username_key"], "token-b")
    auth.bind_token(account_a["username_key"], "token-a")
    auth.bind_token(account_b["username_key"], "token-b")
    session_store.save_messages(
        "token-a", [{"mid": "a", "ts": 1, "role": "user", "content": "private a"}]
    )
    session_store.save_messages(
        "token-b", [{"mid": "b", "ts": 1, "role": "user", "content": "private b"}]
    )

    adopted = []
    monkeypatch.setattr(auth, "ensure_token", lambda: "token-a")
    monkeypatch.setattr(auth, "adopt_token", lambda token: adopted.append(token))
    account_b["primary_token"] = "token-b"
    result = auth.bind_account_to_current_token(account_b)

    assert result["cross_account_blocked"] is True
    assert adopted == ["token-b"]
    assert auth.account_for_token("token-a")["username_key"] == "account-a"
    assert session_store.get_messages("token-a")[0]["content"] == "private a"
    assert session_store.get_messages("token-b")[0]["content"] == "private b"


def test_sidebar_login_switches_to_canonical_token_and_restores_records(
    stores, monkeypatch
):
    pytest.importorskip("streamlit.testing.v1")
    from unittest.mock import patch

    from streamlit.testing.v1 import AppTest

    account = auth.create_account("ui-user", "password123")
    auth._set_primary_token(account["username_key"], "canonical-ui")
    auth.bind_token(account["username_key"], "canonical-ui")
    session_store.save_messages(
        "canonical-ui",
        [{"mid": "old", "ts": 1.0, "role": "user", "content": "older message"}],
    )
    session_store.save_settings(
        "canonical-ui",
        {
            "sensor_consent": True,
            "tts_autoplay": False,
            "speech_language": "en",
            "font_scale": 1.3,
            "contrast": True,
        },
    )

    with patch("modules.deepseek_service.get_api_key", return_value=None):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
        next(c for c in app.checkbox if c.key == "consent_check_data_v3").set_value(
            True
        ).run(timeout=30)
        next(b for b in app.button if b.key == "accept_external_processing").click().run(
            timeout=30
        )
        anonymous_token = app.session_state["_dl_token"]
        session_store.save_messages(
            anonymous_token,
            [{"mid": "new", "ts": 2.0, "role": "user", "content": "new anonymous"}],
        )
        next(
            x for x in app.sidebar.text_input if x.key == "auth_username_input"
        ).set_value("ui-user")
        next(
            x for x in app.sidebar.text_input if x.key == "auth_password_input"
        ).set_value("password123")
        next(
            b for b in app.sidebar.button if b.key.startswith("FormSubmitter:auth_sidebar_form")
        ).click().run(
            timeout=30
        )

    assert not app.exception
    assert app.query_params["c"] == "canonical-ui"
    assert session_store.get_record(anonymous_token) == {}
    assert [m["mid"] for m in session_store.get_messages("canonical-ui")] == [
        "old",
        "new",
    ]
    assert auth.account_for_token(anonymous_token)["username_key"] == "ui-user"
    assert app.session_state["sensor_consent"] is True
    assert app.session_state["tts_autoplay"] is False
    assert app.session_state["speech_language"] == "en"
    assert app.session_state["a11y"]["font_scale"] == 1.3
    assert app.session_state["a11y"]["contrast"] is True


def test_account_bound_records_survive_anonymous_capacity_eviction(
    stores, monkeypatch
):
    monkeypatch.setattr(session_store, "_MAX_TOKENS", 2)
    session_store.save_messages(
        "bound-token", [{"mid": "keep", "ts": 1, "role": "user", "content": "keep"}]
    )
    session_store.mark_account_bound("bound-token")
    session_store.save_messages(
        "anon-one", [{"mid": "drop", "ts": 2, "role": "user", "content": "drop"}]
    )
    session_store.save_messages(
        "anon-two", [{"mid": "new", "ts": 3, "role": "user", "content": "new"}]
    )

    assert session_store.get_messages("bound-token")[0]["mid"] == "keep"
    assert session_store.get_record("anon-one") == {}
    assert session_store.get_messages("anon-two")[0]["mid"] == "new"


def test_sidebar_register_binds_current_token_without_switching(stores):
    pytest.importorskip("streamlit.testing.v1")
    from unittest.mock import patch

    from streamlit.testing.v1 import AppTest

    with patch("modules.deepseek_service.get_api_key", return_value=None):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
        next(c for c in app.checkbox if c.key == "consent_check_data_v3").set_value(
            True
        ).run(timeout=30)
        next(b for b in app.button if b.key == "accept_external_processing").click().run(
            timeout=30
        )
        token = app.session_state["_dl_token"]
        mode = next(x for x in app.sidebar.radio if x.key == "auth_mode_radio")
        mode.set_value(mode.options[1]).run(timeout=30)
        next(
            x for x in app.sidebar.text_input if x.key == "auth_username_input"
        ).set_value("new-user")
        next(
            x for x in app.sidebar.text_input if x.key == "auth_password_input"
        ).set_value("password123")
        next(
            b for b in app.sidebar.button if b.key.startswith("FormSubmitter:auth_sidebar_form")
        ).click().run(timeout=30)

    assert not app.exception
    assert app.query_params["c"] == token
    account = auth.verify_account("new-user", "password123")
    assert account["primary_token"] == token
    assert auth.account_for_token(token)["username_key"] == "new-user"
    assert session_store.get_record(token).get("account_bound") is True


def test_expired_anonymous_records_pruned_but_account_records_retained(stores):
    import sqlite3
    import time

    session_store.save_messages(
        "old-anon", [{"mid": "old", "ts": 1, "role": "user", "content": "old"}]
    )
    session_store.save_messages(
        "old-bound", [{"mid": "keep", "ts": 1, "role": "user", "content": "keep"}]
    )
    session_store.mark_account_bound("old-bound")
    conn = sqlite3.connect(str(session_store._db_path()))
    try:
        conn.execute(
            "UPDATE records SET updated_at = ? WHERE token IN ('old-anon', 'old-bound')",
            (time.time() - 27 * 3600,),
        )
        conn.commit()
    finally:
        conn.close()

    session_store.get_record("trigger-prune")
    assert session_store.get_record("old-anon") == {}
    assert session_store.get_messages("old-bound")[0]["mid"] == "keep"


def test_login_is_limited_after_five_failed_attempts_and_window_expires(
    stores, monkeypatch
):
    auth.create_account("rate-limited", "password123")
    now = [1_000.0]
    monkeypatch.setattr(auth.time, "time", lambda: now[0])

    for _ in range(auth._MAX_LOGIN_ATTEMPTS):
        assert auth.verify_account("rate-limited", "wrong-password") is None
    with pytest.raises(auth.AuthError) as limited:
        auth.verify_account("rate-limited", "password123")
    assert limited.value.code == "auth_error_rate_limited"

    now[0] += auth._LOGIN_WINDOW_SECONDS + 1
    assert auth.verify_account("rate-limited", "password123") is not None


def test_successful_login_resets_failures_and_unknown_names_do_not_accumulate(
    stores
):
    auth.create_account("reset-limit", "password123")
    for _ in range(auth._MAX_LOGIN_ATTEMPTS - 1):
        assert auth.verify_account("reset-limit", "wrong-password") is None
    assert auth.verify_account("reset-limit", "password123") is not None
    for _ in range(auth._MAX_LOGIN_ATTEMPTS):
        assert auth.verify_account("reset-limit", "wrong-password") is None
    with pytest.raises(auth.AuthError) as limited:
        auth.verify_account("reset-limit", "password123")
    assert limited.value.code == "auth_error_rate_limited"

    for _ in range(8):
        assert auth.verify_account("nonexistent-user", "wrong-password") is None
    conn = sqlite3.connect(str(stores / "auth.sqlite3"))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM login_attempts"
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 1  # only the real account's active failure window remains
