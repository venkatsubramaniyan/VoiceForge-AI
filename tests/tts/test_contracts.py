from collections.abc import AsyncIterator

import pytest

from voiceforge.tts import AudioChunk, TTSProvider


class FakeTTSProvider:
    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text)

    async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
        yield AudioChunk(
            pcm_data=text.encode("utf-8")[:2],
            sample_rate_hz=16_000,
            channel_count=1,
        )


@pytest.mark.asyncio
async def test_provider_contract_streams_audio_chunks():
    provider: TTSProvider = FakeTTSProvider()

    chunks = [chunk async for chunk in provider.stream("Hi")]

    assert len(chunks) == 1
    assert chunks[0].pcm_data == b"Hi"


def test_provider_contract_is_runtime_checkable():
    assert isinstance(FakeTTSProvider(), TTSProvider)
