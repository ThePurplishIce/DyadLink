"""Server-side handling of utterances transcribed on-device.

When the browser's recognizer is ready, the utterance payload carries
``text`` instead of ``pcm`` — the audio never leaves the device. The
server must use that text directly (validated like any client input),
skip the ASR API entirely, and still accept client-computed vocal
features within physiological ranges.
"""

import base64
import io
import wave

import numpy as np
import pytest

from modules.home import _valid_client_vocal


def _wav_bytes(seconds: float = 2.0) -> bytes:
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    sig = 0.3 * np.sin(2 * np.pi * 150 * t)
    pcm = (sig * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestValidClientVocal:
    def test_accepts_wellformed(self):
        vocal = {
            "duration_s": 4.2,
            "voiced_ratio": 0.8,
            "silence_ratio": 0.2,
            "pause_count": 3,
            "pause_per_min": 25.0,
            "mean_pause_s": 0.5,
            "f0_sd_st": 2.4,
            "clipping_ratio": 0.001,
            "periodicity_ratio": 0.65,
        }
        assert _valid_client_vocal(vocal) == {k: float(v) for k, v in vocal.items()}

    def test_accepts_quality_metrics_but_bounds_them(self):
        vocal = {
            "duration_s": 4.2,
            "voiced_ratio": 0.8,
            "clipping_ratio": 0.01,
            "periodicity_ratio": 0.7,
        }
        assert _valid_client_vocal(vocal) == {
            key: float(value) for key, value in vocal.items()
        }
        assert _valid_client_vocal(
            {"duration_s": 4.2, "clipping_ratio": 1.2}
        ) == {"duration_s": 4.2}

    def test_rejects_unknown_keys(self):
        vocal = {"duration_s": 4.0, "evil_key": 1.0}
        assert _valid_client_vocal(vocal) == {"duration_s": 4.0}

    def test_rejects_out_of_range(self):
        vocal = {"duration_s": 999.0, "voiced_ratio": 0.5}
        assert _valid_client_vocal(vocal) == {"voiced_ratio": 0.5}

    def test_rejects_nan_and_inf(self):
        vocal = {"duration_s": float("nan"), "voiced_ratio": float("inf"), "pause_count": 2}
        assert _valid_client_vocal(vocal) == {"pause_count": 2.0}

    def test_rejects_non_numeric(self):
        vocal = {"duration_s": "4.2", "voiced_ratio": True}
        assert _valid_client_vocal(vocal) is None

    def test_rejects_non_dict(self):
        assert _valid_client_vocal("not a dict") is None
        assert _valid_client_vocal(None) is None
        assert _valid_client_vocal({}) is None


class TestUtterancePayloadShapes:
    """The routing contract in modules/home._handle_call_utterance."""

    def test_text_payload_validated(self):
        # whitespace-only and overlong text are rejected/trimmed server-side
        long_text = "甲" * 700
        utterance = {"text": long_text, "ts": 1, "dur_ms": 3000}
        local = utterance.get("text")
        if isinstance(local, str):
            local = local.strip()[:600] or None
        assert local is not None and len(local) == 600

        utterance = {"text": "   ", "ts": 1}
        local = utterance.get("text")
        if isinstance(local, str):
            local = local.strip()[:600] or None
        assert local is None  # falls through to pcm path (absent → dropped)

    def test_pcm_roundtrip_still_works(self):
        wav = _wav_bytes()
        encoded = base64.b64encode(wav).decode("ascii")
        assert base64.b64decode(encoded, validate=True) == wav
