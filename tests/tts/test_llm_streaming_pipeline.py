import asyncio

import pytest

import voiceforge.voice_pipeline as pipeline
from test_incremental_playback import played_samples, rig
from test_llm_text_source import (
    CancellationResistantStream, FakeClient, FakeOpenAIStream, completed, event,
)
from test_playback import FakeRawOutputStream
from voiceforge.tts import StreamingInterruptionHandle
from voiceforge.tts.llm_text_source import LLMStreamError


@pytest.fixture
def streaming_pipeline(rig, monkeypatch):
    player, provider, output, draining, _ = rig
    monkeypatch.setattr(pipeline, "AzureSpeechTTSProvider", lambda: provider)
    playback = player._playback
    monkeypatch.setattr(
        pipeline, "PCMPlayback",
        lambda: type(playback)(
            playback._output_stream_factory,
            stall_timeout_seconds=0.5,
            drain_margin_seconds=0.5,
        ),
    )
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "fake-deployment")
    return provider, output, draining


def llm_stream(release=None):
    return FakeOpenAIStream([
        event("response.output_text.delta", delta="First. "),
        event("response.output_text.delta", delta="Second! Final tail"),
        completed(),
    ], after_first=release)


async def finish(task):
    if not task.done():
        task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)


@pytest.mark.asyncio
async def test_real_pipeline_audio_precedes_llm_completion(
    streaming_pipeline, monkeypatch, caplog,
):
    provider, output, _ = streaming_pipeline
    caplog.set_level("INFO")
    release = asyncio.Event()
    stream = llm_stream(release)
    client = FakeClient(stream)
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    task = asyncio.create_task(pipeline.speak_incremental_response("question"))
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        assert not release.is_set()
        assert not task.done() and not stream.closed
        assert provider.spoken == ["First."]
        assert played_samples(FakeRawOutputStream.instances[0]) == [1] * 4
        release.set()
        await asyncio.wait_for(task, timeout=1)
        assert provider.spoken == ["First.", "Second!", "Final tail"]
        assert provider.peak == 1
        assert len(FakeRawOutputStream.instances) == 1
        device = FakeRawOutputStream.instances[0]
        assert played_samples(device) == [1] * 4 + [2] * 4 + [3] * 4
        assert device.closed and not device.aborted
        assert stream.closed and client.closed
        assert client.calls == [{
            "model": "fake-deployment", "instructions": pipeline.VOICE_INSTRUCTIONS,
            "input": "question", "stream": True,
        }]
        for stage in (
            "llm_first_text", "text_first_segment", "provider_first_chunk",
            "playback_first_chunk", "llm_complete",
        ):
            assert f"stage={stage}" in caplog.text
    finally:
        release.set()
        await finish(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("late_event", [False, True])
async def test_external_interrupt_closes_llm_and_aborts_playback(
    streaming_pipeline, monkeypatch, late_event,
):
    provider, output, _ = streaming_pipeline
    release = asyncio.Event()

    stream = (
        CancellationResistantStream([
            event("response.output_text.delta", delta="First. "), completed()
        ], after_first=release)
        if late_event else llm_stream(release)
    )
    client = FakeClient(stream)
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    handle = StreamingInterruptionHandle()
    task = asyncio.create_task(
        pipeline.speak_incremental_response("question", interruption_handle=handle)
    )
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(stream.waiting.wait(), timeout=1)
        def interrupt():
            return handle.interrupt(), handle.interrupt()
        assert await asyncio.wait_for(asyncio.to_thread(interrupt), timeout=1) == (
            True, False,
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert stream.closed and client.closed
        assert provider.spoken == ["First."]
        device = FakeRawOutputStream.instances[0]
        assert device.aborted and device.closed
        assert not handle.interrupt()
    finally:
        release.set()
        await finish(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("late_event", [False, True])
async def test_pipeline_supersession_cannot_emit_late_llm_text(
    streaming_pipeline, late_event,
):
    provider, output, _ = streaming_pipeline
    stream_a = llm_stream(asyncio.Event())
    if late_event:
        stream_a = CancellationResistantStream([
            event("response.output_text.delta", delta="First. "), completed()
        ], after_first=asyncio.Event())
    stream_b = llm_stream()
    client_a, client_b = FakeClient(stream_a), FakeClient(stream_b)
    handle = StreamingInterruptionHandle()
    task_a = asyncio.create_task(
        pipeline.speak_incremental_response(
            "A", client=client_a, interruption_handle=handle
        )
    )
    task_b = None
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(stream_a.waiting.wait(), timeout=1)
        task_b = asyncio.create_task(
            pipeline.speak_incremental_response(
                "B", client=client_b, interruption_handle=handle
            )
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task_a, timeout=1)
        await asyncio.wait_for(task_b, timeout=1)
        assert stream_a.closed and stream_b.closed
        assert not client_a.closed and not client_b.closed
        assert provider.spoken == ["First.", "First.", "Second!", "Final tail"]
        device_a, device_b = FakeRawOutputStream.instances
        assert device_a.aborted
        assert device_b.closed and not device_b.aborted
        assert played_samples(device_b) == [2] * 4 + [3] * 4 + [4] * 4
        assert not handle.interrupt()
    finally:
        await finish(task_a)
        if task_b is not None:
            await finish(task_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete", "error"])
async def test_llm_terminal_error_aborts_device_and_discards_tail(
    streaming_pipeline, monkeypatch, terminal,
):
    provider, _, _ = streaming_pipeline
    stream = FakeOpenAIStream([
        event("response.output_text.delta", delta="First. Unfinished"),
        event(terminal),
    ])
    client = FakeClient(stream)
    client.close_error = OSError("client close failed")
    stream.close_error = OSError("stream close failed")
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    with pytest.raises(LLMStreamError):
        await asyncio.wait_for(pipeline.speak_incremental_response("question"), timeout=1)
    assert provider.spoken == ["First."]
    assert stream.closed and client.closed
    assert FakeRawOutputStream.instances[0].aborted


@pytest.mark.asyncio
async def test_interrupt_before_first_llm_delta_closes_client_and_stream(
    streaming_pipeline, monkeypatch,
):
    waiting = asyncio.Event()

    class WaitingStream(FakeOpenAIStream):
        async def __anext__(self):
            waiting.set()
            await asyncio.Event().wait()

    stream = WaitingStream([])
    client = FakeClient(stream)
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    handle = StreamingInterruptionHandle()
    task = asyncio.create_task(
        pipeline.speak_incremental_response("question", interruption_handle=handle)
    )
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
        assert await asyncio.wait_for(asyncio.to_thread(handle.interrupt), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert stream.closed and client.closed
        assert FakeRawOutputStream.instances == []
    finally:
        await finish(task)


@pytest.mark.asyncio
async def test_interrupt_during_synthesis_also_closes_suspended_llm(
    streaming_pipeline, monkeypatch,
):
    provider, output, _ = streaming_pipeline
    provider.block = True
    stream = llm_stream()
    client = FakeClient(stream)
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    handle = StreamingInterruptionHandle()
    task = asyncio.create_task(
        pipeline.speak_incremental_response("question", interruption_handle=handle)
    )
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(provider.synthesizing.wait(), timeout=1)
        assert await asyncio.wait_for(asyncio.to_thread(handle.interrupt), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert stream.closed and client.closed
        assert provider.cancelled.is_set()
        assert provider.spoken == ["First."]
        device = FakeRawOutputStream.instances[0]
        assert device.aborted and 99 not in played_samples(device)
    finally:
        await finish(task)


@pytest.mark.asyncio
async def test_client_cleanup_error_after_success_is_visible(
    streaming_pipeline, monkeypatch,
):
    client = FakeClient(llm_stream())
    client.close_error = OSError("client cleanup failed")
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    with pytest.raises(OSError, match="client cleanup failed"):
        await asyncio.wait_for(pipeline.speak_incremental_response("question"), timeout=1)
    assert client.closed


@pytest.mark.asyncio
async def test_cancel_during_open_closes_owned_client(streaming_pipeline, monkeypatch):
    opening = asyncio.Event()

    class Client(FakeClient):
        async def create(self, **kwargs):
            opening.set()
            await asyncio.Event().wait()

    client = Client(llm_stream())
    monkeypatch.setattr(pipeline, "AsyncOpenAI", lambda **_kwargs: client)
    handle = StreamingInterruptionHandle()
    task = asyncio.create_task(
        pipeline.speak_incremental_response("question", interruption_handle=handle)
    )
    try:
        await asyncio.wait_for(opening.wait(), timeout=1)
        assert await asyncio.wait_for(asyncio.to_thread(handle.interrupt), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert client.closed
        assert FakeRawOutputStream.instances == []
    finally:
        await finish(task)
