import asyncio
from collections.abc import AsyncIterator

import pytest

from voiceforge.tts import AudioChunk
import voiceforge.tts.stream_orchestrator as orchestrator_module
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator


def chunk(value: bytes) -> AudioChunk:
    return AudioChunk(
        pcm_data=value,
        sample_rate_hz=16_000,
        channel_count=1,
        sample_width_bytes=1,
    )


class SequenceProvider:
    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self.started: list[str] = []

    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text)

    async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
        self.started.append(text)
        try:
            yield chunk(f"{text}-1".encode())
            yield chunk(f"{text}-2".encode())
        finally:
            self.cancelled.append(text)


@pytest.mark.asyncio
async def test_stream_yields_all_provider_chunks_in_order():
    orchestrator = TTSStreamOrchestrator(SequenceProvider())

    chunks = [item async for item in orchestrator.stream("hello")]

    assert [item.pcm_data for item in chunks] == [b"hello-1", b"hello-2"]


@pytest.mark.asyncio
async def test_explicit_cancellation_reaches_provider_and_is_idempotent():
    provider = SequenceProvider()
    orchestrator = TTSStreamOrchestrator(provider)
    stream = orchestrator.stream("cancel")
    assert (await anext(stream)).pcm_data == b"cancel-1"

    await orchestrator.cancel()
    await orchestrator.cancel()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert provider.cancelled == ["cancel"]


@pytest.mark.asyncio
async def test_cancellation_timeout_is_loaded_from_dotenv(monkeypatch):
    monkeypatch.setattr(
        orchestrator_module,
        "dotenv_values",
        lambda _path: {
            "VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS": "0.25"
        },
    )
    orchestrator = TTSStreamOrchestrator(SequenceProvider())

    assert orchestrator._cancellation_timeout_seconds == 0.25


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_cancellation_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="positive number"):
        TTSStreamOrchestrator(SequenceProvider(), timeout)


@pytest.mark.asyncio
async def test_invalid_dotenv_cancellation_timeout_is_rejected(monkeypatch):
    monkeypatch.setattr(
        orchestrator_module,
        "dotenv_values",
        lambda _path: {
            "VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS": "not-a-number"
        },
    )

    with pytest.raises(ValueError, match="VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS"):
        TTSStreamOrchestrator(SequenceProvider())


@pytest.mark.asyncio
async def test_new_request_cancels_previous_provider_stream():
    first_wait = asyncio.Event()
    first_cancelled = asyncio.Event()

    class WaitingProvider(SequenceProvider):
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            return self._waiting_stream(text)

        async def _waiting_stream(self, text: str) -> AsyncIterator[AudioChunk]:
            if text == "A":
                try:
                    yield chunk(b"A1")
                    await first_wait.wait()
                    yield chunk(b"A2")
                finally:
                    first_cancelled.set()
            else:
                yield chunk(b"B1")

    provider = WaitingProvider()
    orchestrator = TTSStreamOrchestrator(provider)
    stream_a = orchestrator.stream("A")
    assert (await anext(stream_a)).pcm_data == b"A1"
    pending_a = asyncio.create_task(anext(stream_a))
    await asyncio.sleep(0)

    stream_b = orchestrator.stream("B")
    assert (await anext(stream_b)).pcm_data == b"B1"
    await asyncio.wait_for(first_cancelled.wait(), timeout=1)

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending_a, timeout=1)
    with pytest.raises(StopAsyncIteration):
        await anext(stream_b)


@pytest.mark.asyncio
async def test_stale_chunk_is_not_emitted_after_superseding_request():
    first_cancelled = asyncio.Event()

    class CancellationYieldingProvider(SequenceProvider):
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            return self._stream_with_cancel(text)

        async def _stream_with_cancel(
            self, text: str
        ) -> AsyncIterator[AudioChunk]:
            if text == "A":
                try:
                    yield chunk(b"A-current")
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    first_cancelled.set()
                    yield chunk(b"A-stale")
            else:
                yield chunk(b"B-current")

    orchestrator = TTSStreamOrchestrator(CancellationYieldingProvider())
    stream_a = orchestrator.stream("A")
    assert (await anext(stream_a)).pcm_data == b"A-current"
    pending_a = asyncio.create_task(anext(stream_a))
    await asyncio.sleep(0)

    stream_b = orchestrator.stream("B")
    assert (await anext(stream_b)).pcm_data == b"B-current"
    await asyncio.wait_for(first_cancelled.wait(), timeout=1)

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending_a, timeout=1)
    with pytest.raises(StopAsyncIteration):
        await anext(stream_b)


@pytest.mark.asyncio
async def test_rapid_overlapping_requests_leave_only_latest_active():
    provider = SequenceProvider()
    orchestrator = TTSStreamOrchestrator(provider)
    streams = [orchestrator.stream(text) for text in ("A", "B", "C")]
    pending = [asyncio.create_task(anext(stream)) for stream in streams]
    latest = await asyncio.wait_for(pending[-1], timeout=1)

    assert latest.pcm_data == b"C-1"
    for stale_request in pending[:-1]:
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(stale_request, timeout=1)
    assert provider.started == ["C"]
    await asyncio.gather(*(stream.aclose() for stream in streams))
    assert provider.cancelled == ["C"]


@pytest.mark.asyncio
async def test_cancel_timeout_suppresses_late_audio_and_allows_next_request():
    close_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    waiting_for_audio = asyncio.Event()

    class StuckIterator:
        def __init__(self) -> None:
            self.first = True

        def __aiter__(self) -> "StuckIterator":
            return self

        async def __anext__(self) -> AudioChunk:
            if self.first:
                self.first = False
                return chunk(b"initial")
            waiting_for_audio.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release_cleanup.wait()
                return chunk(b"late")
            raise StopAsyncIteration

        async def aclose(self) -> None:
            close_started.set()
            await release_cleanup.wait()

    class StuckProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            if text == "stuck":
                return StuckIterator()
            return SequenceProvider().stream(text)

    orchestrator = TTSStreamOrchestrator(
        StuckProvider(), cancellation_timeout_seconds=0.02  # type: ignore[arg-type]
    )
    stream = orchestrator.stream("stuck")
    assert (await anext(stream)).pcm_data == b"initial"
    pending = asyncio.create_task(anext(stream))
    await asyncio.wait_for(waiting_for_audio.wait(), timeout=0.2)

    try:
        await asyncio.wait_for(orchestrator.cancel(), timeout=0.2)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(pending, timeout=0.2)

        next_stream = orchestrator.stream("next")
        assert (
            await asyncio.wait_for(anext(next_stream), timeout=0.2)
        ).pcm_data == b"next-1"
        await next_stream.aclose()
    finally:
        release_cleanup.set()
        await asyncio.wait_for(close_started.wait(), timeout=0.2)
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_supersession_does_not_wait_for_old_provider_cleanup():
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    class SlowCloseIterator:
        def __init__(self, text: str) -> None:
            self.text = text
            self.first = True

        def __aiter__(self) -> "SlowCloseIterator":
            return self

        async def __anext__(self) -> AudioChunk:
            if self.first:
                self.first = False
                return chunk((self.text + "-first").encode())
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            if self.text == "A":
                cleanup_started.set()
                await release_cleanup.wait()

    class SlowCloseProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            return SlowCloseIterator(text)

    orchestrator = TTSStreamOrchestrator(
        SlowCloseProvider(), cancellation_timeout_seconds=0.02  # type: ignore[arg-type]
    )
    stream_a = orchestrator.stream("A")
    assert (await anext(stream_a)).pcm_data == b"A-first"
    pending_a = asyncio.create_task(anext(stream_a))
    await asyncio.sleep(0)

    stream_b = orchestrator.stream("B")
    assert (await asyncio.wait_for(anext(stream_b), timeout=0.2)).pcm_data == (
        b"B-first"
    )
    assert cleanup_started.is_set()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending_a, timeout=0.2)
    release_cleanup.set()
    await stream_b.aclose()


@pytest.mark.asyncio
async def test_concurrent_cancel_calls_share_provider_cleanup():
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    close_calls = 0

    class BlockingCloseIterator:
        def __init__(self) -> None:
            self.first = True

        def __aiter__(self) -> "BlockingCloseIterator":
            return self

        async def __anext__(self) -> AudioChunk:
            if self.first:
                self.first = False
                return chunk(b"first")
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            nonlocal close_calls
            close_calls += 1
            cleanup_started.set()
            await release_cleanup.wait()

    class BlockingCloseProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return BlockingCloseIterator()

    orchestrator = TTSStreamOrchestrator(
        BlockingCloseProvider(), cancellation_timeout_seconds=0.5  # type: ignore[arg-type]
    )
    stream = orchestrator.stream("concurrent-cancel")
    await anext(stream)
    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)

    cancellations = [
        asyncio.create_task(orchestrator.cancel()) for _ in range(2)
    ]
    await asyncio.wait_for(cleanup_started.wait(), timeout=0.2)
    await asyncio.sleep(0)
    release_cleanup.set()
    await asyncio.gather(*cancellations)
    with pytest.raises(StopAsyncIteration):
        await pending

    assert close_calls == 1


@pytest.mark.asyncio
async def test_cancel_completion_race_prevents_queued_chunks():
    orchestrator = TTSStreamOrchestrator(SequenceProvider())
    stream = orchestrator.stream("race")

    assert (await anext(stream)).pcm_data == b"race-1"
    await orchestrator.cancel()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_cancel_cleanup_exception_does_not_escape_and_next_request_works(
    caplog,
):
    class CleanupErrorIterator:
        def __init__(self, text: str) -> None:
            self.text = text
            self.first = True

        def __aiter__(self) -> "CleanupErrorIterator":
            return self

        async def __anext__(self) -> AudioChunk:
            if self.text == "bad":
                if self.first:
                    self.first = False
                    return chunk(b"bad")
                await asyncio.Event().wait()
            if self.first:
                self.first = False
                return chunk(b"good")
            raise StopAsyncIteration

        async def aclose(self) -> None:
            if self.text == "bad":
                raise RuntimeError("provider cleanup exploded")

    class CleanupErrorProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            return CleanupErrorIterator(text)

    orchestrator = TTSStreamOrchestrator(CleanupErrorProvider())  # type: ignore[arg-type]
    stream = orchestrator.stream("bad")
    assert (await anext(stream)).pcm_data == b"bad"
    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)

    await orchestrator.cancel()
    with pytest.raises(StopAsyncIteration):
        await pending
    assert "provider stream cleanup failed" in caplog.text

    next_stream = orchestrator.stream("good")
    assert (await anext(next_stream)).pcm_data == b"good"
    await next_stream.aclose()


@pytest.mark.asyncio
async def test_provider_error_survives_timed_out_cleanup():
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    class TimedCleanupIterator:
        def __init__(self) -> None:
            self.first = True

        def __aiter__(self) -> "TimedCleanupIterator":
            return self

        async def __anext__(self) -> AudioChunk:
            if self.first:
                self.first = False
                return chunk(b"before-error")
            raise RuntimeError("original synthesis failure")

        async def aclose(self) -> None:
            cleanup_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release_cleanup.wait()

    class TimedCleanupProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return TimedCleanupIterator()

    orchestrator = TTSStreamOrchestrator(
        TimedCleanupProvider(), cancellation_timeout_seconds=0.02  # type: ignore[arg-type]
    )
    stream = orchestrator.stream("provider-error")
    assert (await anext(stream)).pcm_data == b"before-error"

    try:
        with pytest.raises(RuntimeError, match="original synthesis failure"):
            await asyncio.wait_for(anext(stream), timeout=0.2)
        assert cleanup_started.is_set()
    finally:
        release_cleanup.set()
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_provider_error_reaches_consumer_after_prior_chunks():
    class FailingProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return self._stream()

        async def _stream(self) -> AsyncIterator[AudioChunk]:
            yield chunk(b"before-error")
            raise RuntimeError("provider failed")

    orchestrator = TTSStreamOrchestrator(FailingProvider())  # type: ignore[arg-type]
    stream = orchestrator.stream("failure")

    assert (await anext(stream)).pcm_data == b"before-error"
    with pytest.raises(RuntimeError, match="provider failed"):
        await anext(stream)


@pytest.mark.asyncio
async def test_early_consumer_close_cancels_provider():
    provider = SequenceProvider()
    orchestrator = TTSStreamOrchestrator(provider)
    stream = orchestrator.stream("early-close")

    await anext(stream)
    await stream.aclose()

    assert provider.cancelled == ["early-close"]


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_provider_error(caplog):
    class FailingCleanupStream:
        def __init__(self) -> None:
            self._yielded = False

        def __aiter__(self) -> "FailingCleanupStream":
            return self

        async def __anext__(self) -> AudioChunk:
            if not self._yielded:
                self._yielded = True
                return chunk(b"before-cleanup-failure")
            raise RuntimeError("original provider failure")

        async def aclose(self) -> None:
            raise ValueError("cleanup failed")

    class FailingCleanupProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return FailingCleanupStream()

    orchestrator = TTSStreamOrchestrator(
        FailingCleanupProvider()  # type: ignore[arg-type]
    )
    stream = orchestrator.stream("cleanup")
    assert (await anext(stream)).pcm_data == b"before-cleanup-failure"

    with pytest.raises(RuntimeError, match="original provider failure"):
        await anext(stream)
    assert "cleanup failed after stream error" in caplog.text


@pytest.mark.asyncio
async def test_provider_failure_does_not_leave_unhandled_task_exception():
    unhandled: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    class ImmediateFailureProvider:
        def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return self._stream()

        async def _stream(self) -> AsyncIterator[AudioChunk]:
            raise RuntimeError("background provider failure")
            yield chunk(b"unreachable")

    try:
        stream = TTSStreamOrchestrator(
            ImmediateFailureProvider()  # type: ignore[arg-type]
        ).stream("failure")
        with pytest.raises(RuntimeError, match="background provider failure"):
            await anext(stream)
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert unhandled == []
