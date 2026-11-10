"""Paid synthesis only after explicit project-root .env opt-in; no device/audio files."""

import pytest

from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSProvider
from voiceforge.tts.openai_speech_adapter import OpenAISpeechTTSProvider
from voiceforge.tts.settings import enabled


@pytest.mark.tts_live
@pytest.mark.parametrize("provider_type", [AzureSpeechTTSProvider, OpenAISpeechTTSProvider])
async def test_real_provider_pcm(provider_type):
    if not enabled("VOICEFORGE_RUN_TTS_COMPARISON_LIVE"):
        pytest.skip("Set root .env VOICEFORGE_RUN_TTS_COMPARISON_LIVE=1 for paid tests")
    provider = provider_type()
    stream = provider.stream("VoiceForge speech provider verification.")
    count = 0
    metadata = None
    try:
        async for chunk in stream:
            current = (chunk.sample_rate_hz, chunk.channel_count, chunk.sample_width_bytes)
            if metadata is None:
                metadata = current
            assert current == metadata
            assert chunk.channel_count == 1 and chunk.sample_width_bytes == 2
            count += len(chunk.pcm_data)
    finally:
        await stream.aclose()
    assert count > 0
