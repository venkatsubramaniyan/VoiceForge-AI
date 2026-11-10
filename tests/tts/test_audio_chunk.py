import pytest
from pydantic import ValidationError

from voiceforge.tts import AudioChunk


def test_audio_chunk_accepts_complete_interleaved_pcm_frames():
    chunk = AudioChunk(
        pcm_data=b"\x00\x00\x01\x00",
        sample_rate_hz=24_000,
        channel_count=2,
        sample_width_bytes=2,
    )

    assert chunk.sample_rate_hz == 24_000
    assert chunk.channel_count == 2
    assert chunk.sample_width_bytes == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pcm_data", b""),
        ("sample_rate_hz", 0),
        ("sample_rate_hz", True),
        ("channel_count", 0),
        ("channel_count", False),
        ("sample_width_bytes", 0),
        ("sample_width_bytes", 5),
    ],
)
def test_audio_chunk_rejects_invalid_metadata_and_empty_data(field, value):
    values = {
        "pcm_data": b"\x00\x00",
        "sample_rate_hz": 24_000,
        "channel_count": 1,
        "sample_width_bytes": 2,
    }
    values[field] = value

    with pytest.raises(ValidationError):
        AudioChunk(**values)


def test_audio_chunk_rejects_incomplete_pcm_frame():
    with pytest.raises(ValidationError, match="complete audio frames"):
        AudioChunk(
            pcm_data=b"\x00\x00\x01",
            sample_rate_hz=24_000,
            channel_count=2,
            sample_width_bytes=2,
        )


def test_audio_chunk_is_immutable():
    chunk = AudioChunk(
        pcm_data=b"\x00\x00",
        sample_rate_hz=16_000,
        channel_count=1,
    )

    with pytest.raises(ValidationError):
        chunk.sample_rate_hz = 8_000
