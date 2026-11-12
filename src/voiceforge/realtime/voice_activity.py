from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechActivity:
    rms: float
    speech_started: bool
    speech_ended: bool
    candidate_started_at: float | None = None


class RmsVoiceActivityGate:
    """Confirm sustained PCM energy before treating it as speech activity."""

    def __init__(
        self,
        *,
        threshold: float,
        minimum_speech_frames: int,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Speech RMS threshold must be between 0 and 1")
        if minimum_speech_frames < 1:
            raise ValueError("Minimum speech frame count must be positive")
        self._threshold = threshold
        self._minimum_speech_frames = minimum_speech_frames
        self._candidate_frames = 0
        self._candidate_started_at: float | None = None
        self._active = False

    @staticmethod
    def _rms(pcm: bytes) -> float:
        if not pcm or len(pcm) % 2:
            raise ValueError("Speech activity input must be nonempty 16-bit PCM")
        count = len(pcm) // 2
        mean_square = sum(
            sample * sample
            for (sample,) in struct.iter_unpack("<h", pcm)
        ) / count
        return math.sqrt(mean_square) / 32768

    def process(self, pcm: bytes) -> SpeechActivity:
        rms = self._rms(pcm)
        if rms < self._threshold:
            was_active = self._active
            self._candidate_frames = 0
            self._candidate_started_at = None
            self._active = False
            return SpeechActivity(rms, False, was_active)

        if self._candidate_frames == 0:
            self._candidate_started_at = time.monotonic()
        self._candidate_frames += 1
        if not self._active and self._candidate_frames >= self._minimum_speech_frames:
            self._active = True
            return SpeechActivity(
                rms,
                True,
                False,
                self._candidate_started_at,
            )
        return SpeechActivity(rms, False, False, self._candidate_started_at)

    def reset(self) -> None:
        self._candidate_frames = 0
        self._candidate_started_at = None
        self._active = False
