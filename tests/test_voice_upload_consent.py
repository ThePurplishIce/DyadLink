from modules import consent


def test_previous_fallback_opt_in_does_not_authorize_cloud_only_asr(monkeypatch):
    settings = {
        "cloud_asr_consent": True,
        "cloud_asr_consent_version": consent.CLOUD_ASR_CONSENT_VERSION - 1,
    }
    saved = []
    monkeypatch.setattr(consent, "current_token", lambda: "test-token")
    monkeypatch.setattr(
        consent.session_store,
        "save_settings",
        lambda token, value: saved.append((token, dict(value))),
    )

    assert consent._load_cloud_asr_consent(settings) is False
    assert settings["cloud_asr_consent"] is False
    assert settings["cloud_asr_consent_version"] == consent.CLOUD_ASR_CONSENT_VERSION
    assert saved == [("test-token", settings)]
