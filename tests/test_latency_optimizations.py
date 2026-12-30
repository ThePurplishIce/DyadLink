"""Latency-optimisation tests for the voice pipeline."""

import time
from pathlib import Path

from modules.home import claim_speculative_asr, start_speculative_asr
from modules.voice_turn import VoiceTurnState, run_voice_turn


def _instant_synth(text):
    return f"audio:{text}".encode()


def test_first_clause_split_starts_synthesis_before_sentence_end():
    """The first segment may be cut at a clause ender so TTS starts sooner."""
    state = VoiceTurnState()
    # One long sentence with a comma: without clause cutting, synthesis
    # would wait for the full stop.
    tokens = ["今天早上天氣很好", "，", "我出門散步了", "。"]
    run_voice_turn(state, iter(tokens), _instant_synth)
    snap = state.snapshot()
    assert snap["done"]
    texts = [seg.decode().removeprefix("audio:") for seg in snap["segments"]]
    # First segment must end at the clause ender, not the sentence end.
    assert texts[0] == "今天早上天氣很好，"
    assert "".join(texts).replace("，", "，").endswith("。")
    assert len(snap["segments"]) == 2


def test_short_first_sentence_not_clause_split():
    """A sentence completing before any clause ender stays one segment."""
    state = VoiceTurnState()
    tokens = ["嗯", "，", "好的。"]
    run_voice_turn(state, iter(tokens), _instant_synth)
    snap = state.snapshot()
    texts = [seg.decode().removeprefix("audio:") for seg in snap["segments"]]
    # Clause ender arrives after only 1 char — below the minimum, no split.
    assert texts == ["嗯，好的。"]


def test_later_sentences_not_clause_split():
    """Only the FIRST segment uses clause cutting; later ones stay sentences."""
    state = VoiceTurnState()
    tokens = ["好。", "今天早上", "，", "很好。"]
    run_voice_turn(state, iter(tokens), _instant_synth)
    snap = state.snapshot()
    texts = [seg.decode().removeprefix("audio:") for seg in snap["segments"]]
    assert texts == ["好。", "今天早上，很好。"]


def test_speculative_asr_cache_roundtrip():
    key = "tok:12345"
    start_speculative_asr(key, b"pcm-bytes", lambda: "transcript-result")
    entry = claim_speculative_asr(key)
    assert entry is not None
    assert entry["future"].result(timeout=5) == "transcript-result"
    assert entry["audio"] == b"pcm-bytes"
    # One-shot: second claim misses.
    assert claim_speculative_asr(key) is None


def test_speculative_asr_unknown_key_misses():
    assert claim_speculative_asr("tok:never-seen") is None


def test_cloud_audio_is_not_speculatively_uploaded_before_the_final_turn():
    source = Path("components/vision/main.js").read_text(encoding="utf-8")
    assert 'setStateValue("spec_utterance", { pcm:' not in source
    assert 'setStateValue("utterance", obj)' in source
