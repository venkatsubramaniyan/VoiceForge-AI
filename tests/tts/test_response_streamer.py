import asyncio
from collections.abc import AsyncIterator

import pytest

from voiceforge.tts import AudioChunk, LLMResponseAudioStreamer
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator


def audio(value: bytes) -> AudioChunk:
    return AudioChunk(
        pcm_data=value,
        sample_rate_hz=24_000,
        channel_count=1,
        sample_width_bytes=2,
    )


class ResponseProvider:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.closed: list[str] = []

    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text)

    async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
        self.started.append(text)
        try:
            yield audio(b"\x01\x00")
            yield audio(b"\x02\x00")
        finally:
            self.closed.append(text)


@pytest.fixture
def streamer_and_provider():
    provider = ResponseProvider()
    orchestrator = TTSStreamOrchestrator(
        provider,
        cancellation_timeout_seconds=0.1,
    )
    return LLMResponseAudioStreamer(orchestrator), provider


@pytest.mark.asyncio
async def test_complete_response_streams_incremental_audio_chunks(
    streamer_and_provider,
):
    streamer, provider = streamer_and_provider

    chunks = [item async for item in streamer.stream_response("Okay")]

    assert [item.pcm_data for item in chunks] == [b"\x01\x00", b"\x02\x00"]
    assert all(item.sample_rate_hz == 24_000 for item in chunks)
    assert provider.started == ["Okay"]
    assert provider.closed == ["Okay"]


@pytest.mark.asyncio
async def test_empty_or_whitespace_response_yields_no_audio(
    streamer_and_provider,
):
    streamer, provider = streamer_and_provider

    assert [item async for item in streamer.stream_response("")] == []
    assert [item async for item in streamer.stream_response(" \t\n")] == []
    assert provider.started == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["cancel", "interrupt"])
async def test_explicit_cancellation_and_interruption_stop_audio(
    streamer_and_provider, operation
):
    streamer, provider = streamer_and_provider
    stream = streamer.stream_response("Hi")
    assert (await anext(stream)).pcm_data == b"\x01\x00"

    await getattr(streamer, operation)()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert provider.closed == ["Hi"]


@pytest.mark.asyncio
async def test_later_response_supersedes_and_suppresses_stale_audio():
    cancelled_a = asyncio.Event()

    class SupersedingProvider(ResponseProvider):
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            return self._controlled_stream(text)

        async def _controlled_stream(
            self, text: str
        ) -> AsyncIterator[AudioChunk]:
            self.started.append(text)
            try:
                if text == "response A":
                    yield audio(b"A1")
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        cancelled_a.set()
                        yield audio(b"AS")
                else:
                    yield audio(b"B1")
                    yield audio(b"B2")
            finally:
                self.closed.append(text)

    provider = SupersedingProvider()
    streamer = LLMResponseAudioStreamer(
        TTSStreamOrchestrator(provider, cancellation_timeout_seconds=0.1)
    )
    stream_a = streamer.stream_response("response A")
    assert (await anext(stream_a)).pcm_data == b"A1"
    pending_a = asyncio.create_task(anext(stream_a))
    await asyncio.sleep(0)

    stream_b = streamer.stream_response("response B")
    chunks_b = [item async for item in stream_b]
    assert [item.pcm_data for item in chunks_b] == [b"B1", b"B2"]
    assert cancelled_a.is_set()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending_a, timeout=1)


@pytest.mark.asyncio
async def test_provider_failure_propagates_through_response_component():
    class BrokenProvider(ResponseProvider):
        async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
            self.started.append(text)
            yield audio(b"OK")
            raise RuntimeError("synthesis unavailable")

    provider = BrokenProvider()
    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(provider))
    stream = streamer.stream_response("response")

    assert (await anext(stream)).pcm_data == b"OK"
    with pytest.raises(RuntimeError, match="synthesis unavailable"):
        await anext(stream)


@pytest.mark.asyncio
async def test_early_close_cleans_provider_stream():
    actual_provider = ResponseProvider()
    streamer = LLMResponseAudioStreamer(
        TTSStreamOrchestrator(actual_provider)
    )
    stream = streamer.stream_response("Close")

    await anext(stream)
    await stream.aclose()

    assert actual_provider.closed == ["Close"]


@pytest.mark.asyncio
async def test_shutdown_cancels_active_response_and_can_be_repeated(
    streamer_and_provider,
):
    streamer, provider = streamer_and_provider
    stream = streamer.stream_response("Bye")
    await anext(stream)

    await streamer.shutdown()
    await streamer.shutdown()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert provider.closed == ["Bye"]


@pytest.mark.asyncio
async def test_no_unhandled_task_exceptions_on_provider_failure():
    unhandled: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    class ImmediateFailureProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return self._stream()

        async def _stream(self) -> AsyncIterator[AudioChunk]:
            raise RuntimeError("provider failed")
            yield audio(b"unreachable")

    streamer = LLMResponseAudioStreamer(
        TTSStreamOrchestrator(ImmediateFailureProvider())  # type: ignore[arg-type]
    )
    try:
        with pytest.raises(RuntimeError, match="provider failed"):
            await anext(streamer.stream_response("response"))
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert unhandled == []
