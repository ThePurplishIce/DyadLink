"""Opt-in, non-diagnostic cross-modal change cues against a personal baseline.

This module compares coarse per-turn voice and facial-movement features with
the same person's prior observations. It deliberately emits no emotion,
condition, risk, or probability label.
"""

from __future__ import annotations

from typing import Any

from modules import baseline

MIN_AUDIO_DURATION_S = 1.5
MIN_VOICED_RATIO = 0.15
MIN_FACE_FRAMES = 30
MIN_FACE_COVERAGE = 0.70
MIN_FACE_POSE_RATIO = 0.65
MIN_LIGHTING_RATIO = 0.70
MIN_ABS_Z = 2.5
MAX_CLIPPING_RATIO = 0.02
MIN_PERIODICITY_RATIO = 0.20
MAX_SPECTRAL_FLATNESS = 0.50

_AUDIO_FEATURES = ("pause_per_min", "mean_pause_s", "f0_sd_st")
FACE_FEATURES = ("smile_ratio", "frown_ratio", "expressivity_sd")
# Ignore tiny numeric shifts even when a stable history produces a very large
# z-score. These are engineering noise floors, not clinical cut-offs.
_MIN_ABS_DELTA = {
    "pause_per_min": 2.0,
    "mean_pause_s": 0.25,
    "f0_sd_st": 1.0,
    "smile_ratio": 0.15,
    "frown_ratio": 0.15,
    "expressivity_sd": 0.05,
}
_FACE_BOUNDS = {
    "smile_ratio": (0.0, 1.0),
    "frown_ratio": (0.0, 1.0),
    "expressivity_sd": (0.0, 1.0),
}
_FACE_QUALITY_BOUNDS = {
    "pose_ratio": (MIN_FACE_POSE_RATIO, 1.0),
    "lighting_ratio": (MIN_LIGHTING_RATIO, 1.0),
}

REPLY_CONTEXT = (
    "Optional personal-change cue (experimental, non-diagnostic): this turn "
    "has a quality-checked voice feature and a quality-checked facial-movement "
    "feature that each differ from this user's own earlier observations. This "
    "can reflect ordinary context, fatigue, lighting, camera angle, or noise; "
    "it is not an emotion or health finding. Do not state that a mood, illness, "
    "or risk was detected, do not mention scores or scrutinize appearance, and "
    "do not let this cue override safety instructions. Only if it fits the "
    "conversation, offer one brief, neutral, optional check-in; accept no "
    "answer or a refusal without pressing. If asked why, explain plainly that "
    "the enabled feature compares coarse voice and facial-movement summaries "
    "with the user's own history, may be wrong, and can be switched off."
)


def sanitize_visual_turn(value: object) -> dict[str, float | int]:
    """Validate the small browser-produced visual summary for one utterance."""
    if not isinstance(value, dict):
        return {}
    frames = value.get("frames")
    coverage = value.get("face_ratio")
    if (
        isinstance(frames, bool)
        or not isinstance(frames, int)
        or not MIN_FACE_FRAMES <= frames <= 1800
        or isinstance(coverage, bool)
        or not isinstance(coverage, (int, float))
        or not 0.0 <= float(coverage) <= 1.0
        or float(coverage) < MIN_FACE_COVERAGE
    ):
        return {}

    clean: dict[str, float | int] = {"frames": frames, "face_ratio": float(coverage)}
    for key, (minimum, maximum) in _FACE_QUALITY_BOUNDS.items():
        number = value.get(key)
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not minimum <= float(number) <= maximum
        ):
            return {}
        clean[key] = float(number)
    for key, (low, high) in _FACE_BOUNDS.items():
        number = value.get(key)
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not low <= float(number) <= high
        ):
            continue
        clean[key] = float(number)
    return clean if any(key in clean for key in FACE_FEATURES) else {}


def _quality_checked_voice(voice: object) -> dict[str, float]:
    if not isinstance(voice, dict):
        return {}
    duration = voice.get("duration_s")
    voiced = voice.get("voiced_ratio")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or float(duration) < MIN_AUDIO_DURATION_S
        or isinstance(voiced, bool)
        or not isinstance(voiced, (int, float))
        or float(voiced) < MIN_VOICED_RATIO
    ):
        return {}
    clipping = voice.get("clipping_ratio")
    periodicity = voice.get("periodicity_ratio")
    flatness = voice.get("spectral_flatness")
    if (
        isinstance(clipping, bool)
        or not isinstance(clipping, (int, float))
        or not 0.0 <= float(clipping) <= MAX_CLIPPING_RATIO
    ):
        return {}
    if periodicity is None and flatness is None:
        return {}
    if periodicity is not None and (
        isinstance(periodicity, bool)
        or not isinstance(periodicity, (int, float))
        or not MIN_PERIODICITY_RATIO <= float(periodicity) <= 1.0
    ):
        return {}
    if flatness is not None and (
        isinstance(flatness, bool)
        or not isinstance(flatness, (int, float))
        or not 0.0 <= float(flatness) < MAX_SPECTRAL_FLATNESS
    ):
        return {}
    return {
        key: float(voice[key])
        for key in _AUDIO_FEATURES
        if isinstance(voice.get(key), (int, float))
        and not isinstance(voice.get(key), bool)
    }


def evaluate_turn(
    token: str,
    voice: object,
    visual: object,
) -> dict[str, Any] | None:
    """Return a transient cue only when both modalities depart from history.

    No current feature is written here. Existing baseline samples are used
    only for comparison; the per-turn visual summary is transient.
    """
    voice_features = _quality_checked_voice(voice)
    visual_features = sanitize_visual_turn(visual)
    if not voice_features or not visual_features:
        return None

    stats = baseline.quality_feature_stats(token)
    audio_flags = [
        key
        for key, value in voice_features.items()
        if key in stats
        and abs(value - float(stats[key].get("mean") or 0.0))
        >= _MIN_ABS_DELTA[key]
        and (z := baseline.zscore(key, value, stats)) is not None
        and abs(z) >= MIN_ABS_Z
    ]
    face_flags = [
        key
        for key in FACE_FEATURES
        if key in visual_features
        and key in stats
        and abs(
            float(visual_features[key]) - float(stats[key].get("mean") or 0.0)
        )
        >= _MIN_ABS_DELTA[key]
        and (z := baseline.zscore(key, float(visual_features[key]), stats)) is not None
        and abs(z) >= MIN_ABS_Z
    ]
    if not audio_flags or not face_flags:
        return None
    return {
        "modalities": ("voice", "face"),
        "voice_features": tuple(audio_flags),
        "face_features": tuple(face_flags),
        "reply_context": REPLY_CONTEXT,
    }


def reply_context_if_current(
    context: object,
    *,
    enabled: bool,
    captured_epoch: object,
    current_epoch: object,
) -> str | None:
    """Drop a queued hint if its opt-in period has ended or changed."""
    if (
        not enabled
        or not isinstance(context, str)
        or not context.strip()
        or captured_epoch != current_epoch
    ):
        return None
    return context
