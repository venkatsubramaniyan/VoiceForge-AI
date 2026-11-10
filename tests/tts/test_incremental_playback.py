import asyncio
from collections.abc import AsyncIterator

import pytest

from test_playback import FakeCallbackAbort, FakeCallbackStop, FakeRawOutputStream
from voiceforge.tts import (
    AudioChunk,
    LLMResponseAudioStreamer,
    PCMPlayback,
    StreamingInterruptionHandle,
    StreamingResponsePlayer,
    TTSStreamOrchestrator,
)
from voiceforge.tts.text_segmenter import StreamingTextSegmenter


def audio(value: int, *, rate: int = 24_000) -> AudioChunk:
    return AudioChunk(
        pcm_data=bytes((value, 0)) * 4,
        sample_rate_hz=rate,
        channel_count=1,
        sample_width_bytes=2,
    )


async def text(*parts: str) -> AsyncIterator[str]:
    for part in parts:
        yield part


@pytest.fixture
async def rig(monkeypatch):
    import voiceforge.tts.playback as playback_module

    FakeRawOutputStream.instances = []
    monkeypatch.setattr(playback_module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(playback_module.sd, "CallbackAbort", FakeCallbackAbort)
    output = asyncio.Event()
    draining = asyncio.Event()

    class Device(FakeRawOutputStream):
        def _pump(self) -> None:
            super()._pump()
            if self.output:
                output.set()

    class Playback(PCMPlayback):
        async def _wait_for_drain(self, session, output_stream):
            draining.set()
            await super()._wait_for_drain(session, output_stream)

    class Provider:
        def __init__(self):
            self.spoken = []
            self.active = 0
            self.peak = 0
            self.closed = []
            self.cancelled = asyncio.Event()
            self.synthesizing = asyncio.Event()
            self.release = asyncio.Event()
            self.block = False
            self.fail = False
            self.bad_metadata = False
            self.cleanup_fails = False

        async def stream(self, sentence):
            self.spoken.append(sentence)
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                yield audio(
                    len(self.spoken),
                    rate=16_000 if self.bad_metadata and len(self.spoken) > 1
                    else 24_000,
                )
                self.synthesizing.set()
                if self.block:
                    try:
                        await self.release.wait()
                    except asyncio.CancelledError:
                        self.cancelled.set()
                        yield audio(99)
                        raise
                if self.fail:
                    raise ValueError("synthesis failed")
            finally:
                self.active -= 1
                self.closed.append(sentence)
                if self.cleanup_fails:
                    raise OSError("provider close failed")

    provider = Provider()
    orchestrator = TTSStreamOrchestrator(provider, cancellation_timeout_seconds=0.1)
    streamer = LLMResponseAudioStreamer(orchestrator)
    playback = Playback(Device, stall_timeout_seconds=0.5, drain_margin_seconds=0.5)
    player = StreamingResponsePlayer(streamer, playback)
    loop = asyncio.get_running_loop()
    unhandled = []
    previous = loop.get_exception_handler()
    baseline = asyncio.all_tasks()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        yield player, provider, output, draining, streamer
    finally:
        provider.release.set()
        await asyncio.wait_for(player.shutdown(), timeout=1)
        remaining = asyncio.all_tasks() - baseline - {asyncio.current_task()}
        if remaining:
            await asyncio.wait_for(
                asyncio.gather(*remaining, return_exceptions=True), timeout=1
            )
        loop.set_exception_handler(previous)
        assert not unhandled
        assert not (asyncio.all_tasks() - baseline - {asyncio.current_task()})


async def finish(task):
    if not task.done():
        task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)


def played_samples(device):
    return [
        device.output[index]
        for index in range(0, len(device.output), 2)
        if device.output[index] != 0
    ]


@pytest.mark.asyncio
async def test_audio_plays_before_text_finishes_in_one_ordered_session(rig):
    player, provider, output, _, _ = rig
    release = asyncio.Event()
    completed = asyncio.Event()
    closed = asyncio.Event()

    async def source():
        try:
            yield "First. "
            await release.wait()
            yield "Second! Last tail"
            completed.set()
        finally:
            closed.set()

    task = asyncio.create_task(player.speak_text(source()))
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        assert not completed.is_set()
        assert provider.spoken == ["First."]
        assert played_samples(FakeRawOutputStream.instances[0]) == [1] * 4
        release.set()
        await asyncio.wait_for(task, timeout=1)
        assert provider.spoken == ["First.", "Second!", "Last tail"]
        assert provider.peak == 1
        assert provider.closed == provider.spoken
        assert completed.is_set() and closed.is_set()
        assert len(FakeRawOutputStream.instances) == 1
        device = FakeRawOutputStream.instances[0]
        assert played_samples(device) == [1] * 4 + [2] * 4 + [3] * 4
        assert device.callback_stop_count == device.finished_callback_count == 1
        assert device.closed and not device.aborted
    finally:
        release.set()
        await finish(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["text", "synthesis", "drain"])
@pytest.mark.parametrize("external", [False, True])
async def test_interrupt_stops_all_stages_and_repeated_calls_are_safe(
    rig, stage, external,
):
    player, provider, output, draining, _ = rig
    waiting = asyncio.Event()
    closed = asyncio.Event()
    provider.block = stage == "synthesis"
    handle = StreamingInterruptionHandle()

    async def source():
        try:
            yield "First. "
            if stage == "text":
                waiting.set()
                await asyncio.Event().wait()
            elif stage == "synthesis":
                pytest.fail("No further text reads while synthesis is blocked")
        finally:
            closed.set()

    task = asyncio.create_task(player.speak_text(source()))
    try:
        with handle.track(task):
            if stage == "text":
                await asyncio.wait_for(waiting.wait(), timeout=1)
            elif stage == "synthesis":
                await asyncio.wait_for(provider.synthesizing.wait(), timeout=1)
            else:
                await asyncio.wait_for(draining.wait(), timeout=1)
            if stage != "drain":
                await asyncio.wait_for(output.wait(), timeout=1)
            if external:
                def interrupt():
                    return handle.interrupt(), handle.interrupt()
                assert await asyncio.wait_for(
                    asyncio.to_thread(interrupt), timeout=1
                ) == (True, False)
            else:
                await asyncio.wait_for(player.interrupt(), timeout=1)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        await asyncio.wait_for(player.interrupt(), timeout=1)
        assert not handle.interrupt()
        assert closed.is_set()
        assert provider.spoken == ["First."]
        device = FakeRawOutputStream.instances[0]
        assert device.aborted and device.closed
        assert 99 not in played_samples(device)
        if stage == "synthesis":
            assert provider.cancelled.is_set()
    finally:
        await finish(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["late_text", "late_audio"])
@pytest.mark.parametrize("replacement", ["incremental", "complete"])
async def test_supersession_never_restarts_old_response(rig, stage, replacement):
    player, provider, output, _, _ = rig
    waiting = asyncio.Event()
    closed = asyncio.Event()
    provider.block = stage == "late_audio"

    async def old_text():
        try:
            yield "Old first. "
            if stage == "late_text":
                waiting.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    yield "Old stale. "
        finally:
            closed.set()

    old = asyncio.create_task(player.speak_text(old_text()))
    new = None
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(
            (waiting if stage == "late_text" else provider.synthesizing).wait(),
            timeout=1,
        )
        provider.block = False
        new = asyncio.create_task(
            player.speak_text(text("New first. New tail"))
            if replacement == "incremental"
            else player.speak("New first.")
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(old, timeout=1)
        await asyncio.wait_for(new, timeout=1)
        assert closed.is_set()
        assert "Old stale." not in provider.spoken
        assert provider.spoken == (
            ["Old first.", "New first.", "New tail"]
            if replacement == "incremental"
            else ["Old first.", "New first."]
        )
        old_device, new_device = FakeRawOutputStream.instances
        assert old_device.aborted and old_device.closed
        assert new_device.closed and not new_device.aborted
        assert 99 not in played_samples(old_device)
        assert played_samples(new_device) == (
            [2] * 4 + [3] * 4 if replacement == "incremental" else [2] * 4
        )
    finally:
        await finish(old)
        if new is not None:
            await finish(new)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["text", "synthesis", "metadata"])
async def test_errors_propagate_abort_playback_and_close_source(rig, failure):
    player, provider, _, _, _ = rig
    closed = asyncio.Event()
    provider.fail = failure == "synthesis"
    provider.bad_metadata = failure == "metadata"

    async def source():
        try:
            yield "First. "
            if failure == "text":
                raise ValueError("upstream failed")
            yield "Second. "
        finally:
            closed.set()

    with pytest.raises(ValueError):
        await asyncio.wait_for(player.speak_text(source()), timeout=1)
    assert closed.is_set()
    assert provider.active == 0
    assert FakeRawOutputStream.instances[0].aborted


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["text", "synthesis", "cancel", "normal"])
async def test_input_cleanup_failure_does_not_replace_primary(rig, failure, caplog):
    player, provider, output, _, _ = rig
    ready = asyncio.Event()
    provider.fail = failure == "synthesis"

    class Source:
        read = False
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.read:
                self.read = True
                return "First. "
            ready.set()
            if failure == "text":
                raise ValueError("upstream failed")
            if failure == "cancel":
                await asyncio.Event().wait()
            raise StopAsyncIteration

        async def aclose(self):
            self.closed = True
            raise OSError("text close failed")

    source = Source()
    task = asyncio.create_task(player.speak_text(source))
    try:
        if failure == "cancel":
            await asyncio.wait_for(ready.wait(), timeout=1)
            await asyncio.wait_for(output.wait(), timeout=1)
            await player.cancel()
        expected = (
            asyncio.CancelledError if failure == "cancel"
            else OSError if failure == "normal" else ValueError
        )
        with pytest.raises(expected):
            await asyncio.wait_for(task, timeout=1)
        assert source.closed
        assert "text close failed" in caplog.text
        assert FakeRawOutputStream.instances[0].aborted
    finally:
        await finish(task)


@pytest.mark.asyncio
async def test_empty_input_creates_no_device_and_direct_audio_api_works(rig):
    player, provider, _, _, streamer = rig
    await asyncio.wait_for(player.speak_text(text("", " \t")), timeout=1)
    assert provider.spoken == []
    assert FakeRawOutputStream.instances == []
    chunks = [
        chunk async for chunk in streamer.stream_text(
            text("First. Final tail"), segmenter=StreamingTextSegmenter(80, 160)
        )
    ]
    assert [chunk.pcm_data for chunk in chunks] == [
        audio(1).pcm_data, audio(2).pcm_data,
    ]


@pytest.mark.asyncio
async def test_direct_audio_early_close_closes_owned_text(rig):
    _, provider, _, _, streamer = rig
    closed = asyncio.Event()

    async def source():
        try:
            yield "First. Unspoken tail"
        finally:
            closed.set()

    stream = streamer.stream_text(source())
    await asyncio.wait_for(anext(stream), timeout=1)
    await asyncio.wait_for(stream.aclose(), timeout=1)
    assert closed.is_set()
    assert provider.spoken == ["First."]


@pytest.mark.asyncio
async def test_shutdown_during_pending_text_prevents_later_segments(rig):
    player, provider, output, _, _ = rig
    closed = asyncio.Event()

    async def source():
        try:
            yield "First. "
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return
        finally:
            closed.set()

    task = asyncio.create_task(player.speak_text(source()))
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(player.shutdown(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert closed.is_set()
        assert provider.spoken == ["First."]
        assert FakeRawOutputStream.instances[0].aborted
        await asyncio.wait_for(player.shutdown(), timeout=1)
    finally:
        await finish(task)


@pytest.mark.asyncio
async def test_provider_cleanup_failure_during_cancel_is_logged(rig, caplog):
    player, provider, output, _, _ = rig
    provider.block = provider.cleanup_fails = True
    task = asyncio.create_task(player.speak_text(text("First. Later.")))
    try:
        await asyncio.wait_for(output.wait(), timeout=1)
        await asyncio.wait_for(player.cancel(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert provider.cancelled.is_set()
        assert provider.spoken == ["First."]
        assert "TTS provider stream cleanup failed" in caplog.text
        assert FakeRawOutputStream.instances[0].closed
    finally:
        await finish(task)


@pytest.mark.asyncio
async def test_audio_iterator_cleanup_failure_preserves_synthesis_error(caplog):
    class BrokenAudio:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ValueError("original synthesis error")

        async def aclose(self):
            raise OSError("audio close error")

    class Orchestrator:
        def stream(self, _text):
            return BrokenAudio()

    streamer = LLMResponseAudioStreamer(Orchestrator())
    with pytest.raises(ValueError, match="original synthesis error"):
        _ = [chunk async for chunk in streamer.stream_text(text("First. "))]
    assert "audio close error" in caplog.text


@pytest.mark.asyncio
async def test_invalid_segmentation_configuration_closes_owned_input(
    rig, monkeypatch,
):
    import voiceforge.tts.text_segmenter as segmenter_module

    _, _, _, _, streamer = rig
    monkeypatch.setattr(
        segmenter_module, "dotenv_values",
        lambda _path: {"VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS": "invalid"},
    )

    class Source:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            pytest.fail("Invalid configuration must not read input")

        async def aclose(self):
            self.closed = True

    source = Source()
    with pytest.raises(ValueError, match="positive integer"):
        _ = [chunk async for chunk in streamer.stream_text(source)]
    assert source.closed
