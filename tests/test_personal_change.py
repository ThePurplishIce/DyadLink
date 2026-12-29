from __future__ import annotations

from modules import baseline, personal_change
from modules.deepseek_service import _build_reply_request


def _baseline_entry(mean: float, sd: float) -> dict[str, float]:
    return {
        "n": float(baseline.MIN_SAMPLES),
        "mean": mean,
        "sd": sd,
        "span": float(baseline.MIN_SPAN_SECONDS),
    }


def _voice(**updates) -> dict[str, float]:
    values = {
        "duration_s": 3.0,
        "voiced_ratio": 0.8,
        "clipping_ratio": 0.0,
        "periodicity_ratio": 0.8,
        "pause_per_min": 8.0,
    }
    values.update(updates)
    return values


def _visual(**updates) -> dict[str, float | int]:
    values: dict[str, float | int] = {
        "frames": 60,
        "face_ratio": 0.9,
        "pose_ratio": 0.9,
        "lighting_ratio": 0.9,
        "smile_ratio": 0.8,
    }
    values.update(updates)
    return values


def test_personal_change_needs_quality_checked_voice_and_face(monkeypatch) -> None:
    monkeypatch.setattr(
        baseline,
        "quality_feature_stats",
        lambda _token: {
            "pause_per_min": _baseline_entry(3.0, 1.0),
            "smile_ratio": _baseline_entry(0.1, 0.1),
        },
    )
    cue = personal_change.evaluate_turn(
        "tok",
        _voice(pause_per_min=7.0),
        _visual(smile_ratio=0.7),
    )
    assert cue is not None
    assert cue["modalities"] == ("voice", "face")
    assert "non-diagnostic" in cue["reply_context"]
    assert "illness" in cue["reply_context"]


def test_personal_change_abstains_on_short_or_low_quality_turn(monkeypatch) -> None:
    monkeypatch.setattr(
        baseline,
        "quality_feature_stats",
        lambda _token: {
            "pause_per_min": _baseline_entry(1.0, 0.2),
            "smile_ratio": _baseline_entry(0.1, 0.1),
        },
    )
    visual = _visual()
    short_voice = _voice(duration_s=0.8)
    noisy_voice = _voice(voiced_ratio=0.08, periodicity_ratio=0.1)
    assert personal_change.evaluate_turn("tok", short_voice, visual) is None
    assert personal_change.evaluate_turn("tok", noisy_voice, visual) is None
    assert personal_change.evaluate_turn("tok", None, visual) is None
    assert personal_change.evaluate_turn(
        "tok",
        _voice(),
        None,
    ) is None
    assert personal_change.evaluate_turn(
        "tok",
        _voice(),
        _visual(face_ratio=0.4),
    ) is None


def test_personal_change_requires_prior_history_for_both_modalities(monkeypatch) -> None:
    monkeypatch.setattr(
        baseline,
        "quality_feature_stats",
        lambda _token: {
            "pause_per_min": _baseline_entry(1.0, 0.2),
            "smile_ratio": {
                "n": float(baseline.MIN_SAMPLES - 1),
                "mean": 0.1,
                "sd": 0.1,
                "span": float(baseline.MIN_SPAN_SECONDS),
            },
        },
    )
    cue = personal_change.evaluate_turn(
        "tok",
        _voice(),
        _visual(),
    )
    assert cue is None


def test_single_modality_deviation_is_treated_as_disagreement(monkeypatch) -> None:
    monkeypatch.setattr(
        baseline,
        "quality_feature_stats",
        lambda _token: {
            "pause_per_min": _baseline_entry(3.0, 1.0),
            "smile_ratio": _baseline_entry(0.1, 0.1),
        },
    )
    assert personal_change.evaluate_turn(
        "tok",
        _voice(pause_per_min=7.0),
        _visual(smile_ratio=0.1),
    ) is None
    assert personal_change.evaluate_turn(
        "tok",
        _voice(pause_per_min=3.0),
        _visual(smile_ratio=0.7),
    ) is None


def test_personal_change_ignores_tiny_shifts_with_near_zero_variance(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        baseline,
        "quality_feature_stats",
        lambda _token: {
            "pause_per_min": _baseline_entry(0.0, 0.0),
            "smile_ratio": _baseline_entry(0.0, 0.0),
        },
    )
    cue = personal_change.evaluate_turn(
        "tok",
        _voice(pause_per_min=0.1),
        _visual(smile_ratio=0.01),
    )
    assert cue is None


def test_personal_change_rejects_clipping_noise_pose_and_bad_light() -> None:
    visual = _visual()
    voice = _voice()
    assert personal_change._quality_checked_voice(
        _voice(clipping_ratio=0.03)
    ) == {}
    assert personal_change._quality_checked_voice(
        _voice(periodicity_ratio=0.1)
    ) == {}
    assert personal_change.sanitize_visual_turn(
        _visual(pose_ratio=0.4)
    ) == {}
    assert personal_change.sanitize_visual_turn(
        _visual(lighting_ratio=0.4)
    ) == {}
    assert personal_change._quality_checked_voice(voice)
    assert personal_change.sanitize_visual_turn(visual)


def test_visual_summary_sanitizer_bounds_fields() -> None:
    assert personal_change.sanitize_visual_turn(
        _visual(smile_ratio=0.7, unexpected="discard")
    ) == {
        "frames": 60,
        "face_ratio": 0.9,
        "pose_ratio": 0.9,
        "lighting_ratio": 0.9,
        "smile_ratio": 0.7,
    }
    assert personal_change.sanitize_visual_turn(
        _visual(frames=30, smile_ratio=float("nan"))
    ) == {}
    assert personal_change.sanitize_visual_turn(
        _visual(frames=29, face_ratio=1.0)
    ) == {}


def test_observation_context_is_appended_after_reply_instructions() -> None:
    context = personal_change.REPLY_CONTEXT
    messages, _model = _build_reply_request(
        [{"role": "user", "content": "最近天气不错。"}],
        user_turns=1,
        response_language="Simplified Chinese",
        empathy=False,
        voice=True,
        observation_context=context,
    )
    system = messages[0]["content"]
    assert system.endswith(context)
    assert "務必只用一至兩個短句回應" in system


def test_queued_context_is_revoked_when_switch_or_epoch_changes() -> None:
    context = personal_change.REPLY_CONTEXT
    assert (
        personal_change.reply_context_if_current(
            context,
            enabled=True,
            captured_epoch="epoch-a",
            current_epoch="epoch-a",
        )
        == context
    )
    assert (
        personal_change.reply_context_if_current(
            context,
            enabled=False,
            captured_epoch="epoch-a",
            current_epoch="epoch-a",
        )
        is None
    )
    assert (
        personal_change.reply_context_if_current(
            context,
            enabled=True,
            captured_epoch="epoch-a",
            current_epoch="epoch-b",
        )
        is None
    )
