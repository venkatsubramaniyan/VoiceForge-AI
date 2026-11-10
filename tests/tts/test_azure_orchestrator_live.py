import asyncio
import os

import pytest

from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSProvider
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator


_LIVE_TIMEOUT_SECONDS = 45
_CLEANUP_TIMEOUT_SECONDS = 8


@pytest.mark.azure_live
@pytest.mark.skipif(
    os.getenv("VOICEFORGE_RUN_AZURE_TTS_LIVE") != "1",
    reason="Set VOICEFORGE_RUN_AZURE_TTS_LIVE=1 to enable live Azure Speech",
)
@pytest.mark.asyncio
async def test_live_azure_adapter_completes_through_orchestrator():
    await asyncio.wait_for(
        _verify_live_synthesis(),
        timeout=_LIVE_TIMEOUT_SECONDS,
    )


async def _verify_live_synthesis() -> None:
    orchestrator = TTSStreamOrchestrator(
        AzureSpeechTTSProvider(),
        cancellation_timeout_seconds=3,
    )
    stream = orchestrator.stream(
        "VoiceForge streaming orchestrator integration check."
    )
    try:
        chunks = [chunk async for chunk in stream]
        assert chunks
        assert all(chunk.pcm_data for chunk in chunks)
        assert all(chunk.sample_rate_hz > 0 for chunk in chunks)
        assert all(chunk.channel_count == 1 for chunk in chunks)
        assert all(chunk.sample_width_bytes == 2 for chunk in chunks)
        assert all(
            len(chunk.pcm_data) % 2 == 0
            for chunk in chunks
        )
    finally:
        await asyncio.wait_for(
            orchestrator.cancel(),
            timeout=_CLEANUP_TIMEOUT_SECONDS,
        )
        await asyncio.wait_for(
            stream.aclose(),
            timeout=_CLEANUP_TIMEOUT_SECONDS,
        )


@pytest.mark.azure_live
@pytest.mark.skipif(
    os.getenv("VOICEFORGE_RUN_AZURE_TTS_LIVE") != "1",
    reason="Set VOICEFORGE_RUN_AZURE_TTS_LIVE=1 to enable live Azure Speech",
)
@pytest.mark.asyncio
async def test_live_azure_orchestrator_cancels_active_stream():
    await asyncio.wait_for(
        _verify_live_cancellation(),
        timeout=_LIVE_TIMEOUT_SECONDS,
    )


async def _verify_live_cancellation() -> None:
    orchestrator = TTSStreamOrchestrator(
        AzureSpeechTTSProvider(),
        cancellation_timeout_seconds=3,
    )
    stream = orchestrator.stream(
        "VoiceForge active cancellation integration check."
    )
    try:
        first_chunk = await asyncio.wait_for(anext(stream), timeout=30)
        assert first_chunk.pcm_data

        await orchestrator.cancel()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=8)
    finally:
        await asyncio.wait_for(
            orchestrator.cancel(),
            timeout=_CLEANUP_TIMEOUT_SECONDS,
        )
        await asyncio.wait_for(
            stream.aclose(),
            timeout=_CLEANUP_TIMEOUT_SECONDS,
        )
