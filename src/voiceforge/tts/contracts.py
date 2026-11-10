from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator


segment_context: ContextVar[tuple[str, int] | None] = ContextVar(
    "tts_segment_context", default=None,
)


class SegmentAudioMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    response_id: str
    segment_id: int = Field(ge=0)
    text_start: int = Field(ge=0)
    text_end: int = Field(ge=0)
    tts_started_at: float
    first_pcm_at: float
    sample_offset: int = Field(ge=0)


class AudioChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pcm_data: bytes = Field(min_length=1, strict=True)
    sample_rate_hz: int = Field(gt=0, strict=True)
    channel_count: int = Field(gt=0, strict=True)
    sample_width_bytes: int = Field(default=2, ge=1, le=4, strict=True)
    segment: SegmentAudioMetadata | None = None

    @model_validator(mode="after")
    def validate_complete_pcm_frames(self) -> "AudioChunk":
        frame_width = self.channel_count * self.sample_width_bytes
        if len(self.pcm_data) % frame_width:
            raise ValueError("PCM data must contain complete audio frames")
        return self


class TTSProviderError(RuntimeError):
    """Base error for text-to-speech provider failures."""


class TTSSynthesisError(TTSProviderError):
    """The provider could not produce valid audio."""


class TTSCancelledError(TTSProviderError):
    """Synthesis was cancelled by the provider."""


@runtime_checkable
class TTSProvider(Protocol):
    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        """Synthesize text and yield audio chunks as they become available."""
        ...
