import struct
import time

import pytest

from voiceforge.realtime.voice_activity import RmsVoiceActivityGate


def pcm_frame(amplitude: int, samples: int = 320) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def test_sustained_speech_confirms_once_and_silence_rearms_gate():
    gate = RmsVoiceActivityGate(threshold=0.05, minimum_speech_frames=3)
    loud = pcm_frame(5000)

    assert not gate.process(loud).speech_started
    assert not gate.process(loud).speech_started
    onset = gate.process(loud)
    assert onset.speech_started
    assert onset.candidate_started_at is not None
    assert not gate.process(loud).speech_started

    ended = gate.process(pcm_frame(0))
    assert ended.speech_ended
    assert not gate.process(loud).speech_started
    assert not gate.process(loud).speech_started
    assert gate.process(loud).speech_started


def test_short_noise_and_below_threshold_audio_do_not_confirm_speech():
    gate = RmsVoiceActivityGate(threshold=0.05, minimum_speech_frames=4)
    assert not gate.process(pcm_frame(5000)).speech_started
    assert not gate.process(pcm_frame(0)).speech_started
    for _ in range(10):
        assert not gate.process(pcm_frame(1000)).speech_started


def test_gate_rejects_invalid_pcm_and_invalid_configuration():
    with pytest.raises(ValueError, match="nonempty 16-bit PCM"):
        RmsVoiceActivityGate._rms(b"\x01")
    with pytest.raises(ValueError, match="threshold"):
        RmsVoiceActivityGate(threshold=0, minimum_speech_frames=1)
    with pytest.raises(ValueError, match="frame count"):
        RmsVoiceActivityGate(threshold=0.05, minimum_speech_frames=0)


def test_speech_detection_reports_monotonic_candidate_start():
    gate = RmsVoiceActivityGate(threshold=0.05, minimum_speech_frames=3)
    loud = pcm_frame(5000)
    before = time.monotonic()
    candidate_started_at = None
    for _ in range(3):
        event = gate.process(loud)
        if event.speech_started:
            candidate_started_at = event.candidate_started_at
    assert candidate_started_at is not None
    assert before <= candidate_started_at <= time.monotonic()
