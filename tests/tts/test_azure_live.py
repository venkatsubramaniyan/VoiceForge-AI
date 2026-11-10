import os

import pytest

from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSProvider


@pytest.mark.azure_live
@pytest.mark.skipif(
    os.getenv("VOICEFORGE_RUN_AZURE_TTS_LIVE") != "1",
    reason="Set VOICEFORGE_RUN_AZURE_TTS_LIVE=1 to enable live Azure Speech",
)
@pytest.mark.asyncio
async def test_live_azure_tts_returns_real_pcm_audio():
    provider = AzureSpeechTTSProvider()

    chunks = [
        chunk
        async for chunk in provider.stream(
            "VoiceForge Azure text to speech integration check."
        )
    ]

    assert chunks
    assert all(chunk.pcm_data for chunk in chunks)
    assert all(chunk.sample_rate_hz > 0 for chunk in chunks)
