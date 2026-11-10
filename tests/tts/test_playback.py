import asyncio
from collections.abc import AsyncIterator

import pytest

from voiceforge.tts import (
    AudioChunk,
    LLMResponseAudioStreamer,
    PCMPlayback,
    StreamingResponsePlayer,
    StreamingInterruptionHandle,
    TTSStreamOrchestrator,
)


class FakeRawOutputStream:
    instances: list["FakeRawOutputStream"] = []

    def __init__(
        self,
        *,
        samplerate,
        channels,
        dtype,
        callback,
        finished_callback,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.latency = 0.025
        self.callback = callback
        self.finished_callback = finished_callback
        self.loop = asyncio.get_running_loop()
        self.output = bytearray()
        self.started = False
        self.aborted = False
        self.closed = False
        self._stopped = False
        self.callback_stop_count = 0
        self.finished_callback_count = 0
        self.instances.append(self)

    def start(self) -> None:
        self.started = True
        self.loop.call_soon(self._pump)

    def _pump(self) -> None:
        if self.closed or self.aborted:
            return
        frame_width = self.channels * 2
        frames = 4
        outdata = bytearray(frames * frame_width)
        try:
            self.callback(outdata, frames, None, None)
            self.output.extend(outdata)
        except FakeCallbackStop:
            self.callback_stop_count += 1
            self.output.extend(outdata)
            self._notify_finished()
            return
        except FakeCallbackAbort:
            self._notify_finished()
            return
        self.loop.call_later(0.001, self._pump)

    def _notify_finished(self) -> None:
        self.finished_callback_count += 1
        self._stopped = True
        self.finished_callback()

    def abort(self) -> None:
        self.aborted = True
        self._stopped = True

    def close(self) -> None:
        self.closed = True

    @property
    def active(self) -> bool:
        return self.started and not self._stopped and not self.closed

    @property
    def stopped(self) -> bool:
        return self._stopped or self.closed


class FakeCallbackStop(Exception):
    pass


class FakeCallbackAbort(Exception):
    pass


@pytest.fixture
def fake_playback(monkeypatch):
    FakeRawOutputStream.instances = []
    import voiceforge.tts.playback as playback_module

    monkeypatch.setattr(playback_module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(playback_module.sd, "CallbackAbort", FakeCallbackAbort)
    return PCMPlayback(
        output_stream_factory=FakeRawOutputStream,
        finish_timeout_seconds=0.2,
        drain_margin_seconds=0.2,
    )


def test_playback_drain_limits_load_from_dotenv(monkeypatch):
    import voiceforge.tts.playback as playback_module

    monkeypatch.setattr(
        playback_module,
        "dotenv_values",
        lambda _path: {
            "VOICEFORGE_TTS_PLAYBACK_STALL_TIMEOUT_SECONDS": "7.5",
            "VOICEFORGE_TTS_PLAYBACK_DRAIN_MARGIN_SECONDS": "1.25",
        },
    )

    playback = PCMPlayback()

    assert playback._stall_timeout_seconds == 7.5
    assert playback._drain_margin_seconds == 1.25


def pcm(
    payload: bytes,
    *,
    sample_rate: int = 24_000,
    channels: int = 1,
    width: int = 2,
) -> AudioChunk:
    return AudioChunk(
        pcm_data=payload,
        sample_rate_hz=sample_rate,
        channel_count=channels,
        sample_width_bytes=width,
    )


async def chunks(*values: AudioChunk) -> AsyncIterator[AudioChunk]:
    for value in values:
        yield value
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_pcm_playback_starts_device_before_stream_finishes(fake_playback):
    produced = asyncio.Event()

    async def incremental_chunks() -> AsyncIterator[AudioChunk]:
        yield pcm(b"\x01\x00")
        produced.set()
        await asyncio.sleep(0.01)
        yield pcm(b"\x02\x00")

    await fake_playback.play(incremental_chunks())

    stream = FakeRawOutputStream.instances[0]
    assert produced.is_set()
    assert stream.started
    assert stream.samplerate == 24_000
    assert stream.channels == 1
    assert stream.dtype == "int16"
    assert b"\x01\x00" in stream.output
    assert b"\x02\x00" in stream.output
    assert stream.closed
    assert stream.callback_stop_count == 1
    assert stream.finished_callback_count == 1
    assert not stream.aborted


@pytest.mark.asyncio
async def test_normal_drain_logs_byte_and_callback_counters(fake_playback, caplog):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")
    payload = b"\x01\x00" * 10

    async def final_chunk() -> AsyncIterator[AudioChunk]:
        yield pcm(payload)

    await fake_playback.play(final_chunk())

    diagnostics = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_completion" in record.getMessage()
    )
    assert "enqueued_bytes=20" in diagnostics
    assert "consumed_bytes=20" in diagnostics
    assert "queued_bytes=0" in diagnostics
    assert "producer_eos=True" in diagnostics
    assert "callback_observed_eos=True" in diagnostics
    assert "callback_stop_raised=True" in diagnostics
    assert "finished_callback_invoked=True" in diagnostics
    assert "natural_finished_callback=True" in diagnostics
    assert "stream_active=False" in diagnostics
    assert "stream_stopped=True" in diagnostics
    assert "frames_per_callback=4" in diagnostics
    assert "output_buffer_bytes=8" in diagnostics
    assert "sample_rate_channels_width=(24000, 1, 2)" in diagnostics
    assert "pending_device_seconds=0.025" in next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_deadlines" in record.getMessage()
    )


@pytest.mark.asyncio
async def test_pcm_playback_stops_after_partially_filled_final_buffer(
    fake_playback,
):
    final_pcm = b"\x01\x00\x02\x00\x03\x00"

    async def final_chunk() -> AsyncIterator[AudioChunk]:
        yield pcm(final_pcm)

    await fake_playback.play(final_chunk())

    stream = FakeRawOutputStream.instances[0]
    assert stream.output[: len(final_pcm)] == final_pcm
    assert stream.output[len(final_pcm) :] == b"\x00\x00"
    assert stream.callback_stop_count == 1
    assert stream.finished_callback_count == 1
    assert not stream.aborted


@pytest.mark.asyncio
async def test_short_audio_completes_with_duration_aware_deadline(
    fake_playback, caplog
):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")
    await fake_playback.play(chunks(pcm(b"\x01\x00" * 24)))

    deadline_log = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_deadlines" in record.getMessage()
    )
    assert "queued_audio_seconds=0.001" in deadline_log
    assert "drain_budget_seconds=" in deadline_log
    assert FakeRawOutputStream.instances[0].callback_stop_count == 1


@pytest.mark.asyncio
async def test_audio_longer_than_ten_seconds_completes_normally(
    monkeypatch, caplog
):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")
    FakeRawOutputStream.instances = []
    import voiceforge.tts.playback as playback_module

    monkeypatch.setattr(playback_module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(playback_module.sd, "CallbackAbort", FakeCallbackAbort)

    class FastOutputStream(FakeRawOutputStream):
        def _pump(self) -> None:
            if self.closed or self.aborted:
                return
            frames = 8192
            outdata = bytearray(frames * self.channels * 2)
            try:
                self.callback(outdata, frames, None, None)
            except FakeCallbackStop:
                self.callback_stop_count += 1
                self.output.extend(outdata)
                self._notify_finished()
                return
            except FakeCallbackAbort:
                self._notify_finished()
                return
            self.output.extend(outdata)
            self.loop.call_later(0.001, self._pump)

    payload = b"\x01\x00" * 318_300

    async def long_audio() -> AsyncIterator[AudioChunk]:
        yield pcm(payload)

    playback = PCMPlayback(
        output_stream_factory=FastOutputStream,
        stall_timeout_seconds=1,
        drain_margin_seconds=0.1,
    )
    await asyncio.wait_for(playback.play(long_audio()), timeout=3)

    deadline_log = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_deadlines" in record.getMessage()
    )
    # Backpressure now plays most of this long response before producer EOS.
    import re
    queued = re.search(r"queued_audio_seconds=([\d.]+)", deadline_log)
    assert queued is not None
    assert float(queued[1]) <= 4.0
    stream = FastOutputStream.instances[0]
    assert stream.callback_stop_count == 1
    assert stream.finished_callback_count == 1
    assert not stream.aborted
    assert stream.output[:len(payload)] == payload


@pytest.mark.asyncio
async def test_pcm_playback_handles_stereo_metadata(fake_playback):
    await fake_playback.play(
        chunks(pcm(b"\x01\x00\x02\x00", channels=2))
    )

    stream = FakeRawOutputStream.instances[0]
    assert stream.channels == 2
    assert stream.samplerate == 24_000


@pytest.mark.asyncio
async def test_pcm_playback_rejects_unsupported_sample_width(fake_playback):
    with pytest.raises(ValueError, match="16-bit"):
        await fake_playback.play(
            chunks(pcm(b"\x01", width=1))
        )
    assert FakeRawOutputStream.instances == []


@pytest.mark.asyncio
async def test_pcm_playback_rejects_metadata_change(fake_playback):
    with pytest.raises(ValueError, match="metadata changed"):
        await fake_playback.play(
            chunks(
                pcm(b"\x01\x00"),
                pcm(b"\x02\x00", sample_rate=16_000),
            )
        )

    assert FakeRawOutputStream.instances[0].aborted


@pytest.mark.asyncio
async def test_cancel_aborts_and_discards_buffered_playback(fake_playback):
    started = asyncio.Event()
    release = asyncio.Event()

    async def endless_chunks() -> AsyncIterator[AudioChunk]:
        yield pcm(b"\x01\x00")
        started.set()
        await release.wait()
        yield pcm(b"\x02\x00")

    play_task = asyncio.create_task(fake_playback.play(endless_chunks()))
    await asyncio.wait_for(started.wait(), timeout=0.2)
    await fake_playback.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await play_task

    stream = FakeRawOutputStream.instances[0]
    assert stream.aborted
    assert stream.closed
    assert b"\x02\x00" not in stream.output


@pytest.mark.asyncio
async def test_device_start_failure_propagates(fake_playback):
    class FailingStream(FakeRawOutputStream):
        def start(self) -> None:
            raise OSError("audio device unavailable")

    failing_playback = PCMPlayback(
        output_stream_factory=FailingStream,
        finish_timeout_seconds=0.2,
    )
    with pytest.raises(OSError, match="audio device unavailable"):
        await failing_playback.play(chunks(pcm(b"\x01\x00")))


@pytest.mark.asyncio
async def test_device_callback_failure_propagates(fake_playback, caplog):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")

    class BrokenCallbackStream(FakeRawOutputStream):
        def start(self) -> None:
            self.started = True
            try:
                self.callback(None, 1, None, None)
            except FakeCallbackAbort:
                self.finished_callback()

    failing_playback = PCMPlayback(
        output_stream_factory=BrokenCallbackStream,
        finish_timeout_seconds=0.2,
    )
    with pytest.raises(RuntimeError, match="device callback failed"):
        await failing_playback.play(chunks(pcm(b"\x01\x00")))

    diagnostics = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_completion" in record.getMessage()
    )
    assert "callback_count=1" in diagnostics
    assert "consumed_bytes=0" in diagnostics
    assert "callback_error_type=TypeError" in diagnostics
    assert "callback_exception_count=1" in diagnostics
    assert "callback_observed_eos=False" in diagnostics


@pytest.mark.asyncio
async def test_missing_device_finished_callback_identifies_playback_timeout(
    fake_playback, caplog
):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")
    FakeRawOutputStream.instances = []

    class DeviceThatNeverFinishes(FakeRawOutputStream):
        def start(self) -> None:
            self.started = True
            self.loop.call_soon(self._pump_without_finished_callback)

        def _pump_without_finished_callback(self) -> None:
            if self.closed or self.aborted:
                return
            outdata = bytearray(8)
            try:
                self.callback(outdata, 4, None, None)
            except FakeCallbackStop:
                self.callback_stop_count += 1
                self.output.extend(outdata)
                return
            except FakeCallbackAbort:
                return
            self.loop.call_later(0.001, self._pump_without_finished_callback)

    class FakeResponseStreamer:
        def stream_response(self, _text: str) -> AsyncIterator[AudioChunk]:
            return self._final_chunk()

        async def _final_chunk(self) -> AsyncIterator[AudioChunk]:
            yield pcm(b"\x01\x00")

        async def cancel(self) -> None:
            return None

    playback = PCMPlayback(
        output_stream_factory=DeviceThatNeverFinishes,
        stall_timeout_seconds=0.02,
        drain_margin_seconds=0.05,
    )
    player = StreamingResponsePlayer(
        FakeResponseStreamer(),  # type: ignore[arg-type]
        playback,
    )

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(player.speak("response"), timeout=1)

    stream = DeviceThatNeverFinishes.instances[0]
    assert stream.callback_stop_count == 1
    assert stream.finished_callback_count == 0
    assert stream.aborted
    diagnostics = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_timeout" in record.getMessage()
    )
    assert "enqueued_bytes=2" in diagnostics
    assert "consumed_bytes=2" in diagnostics
    assert "queued_bytes=0" in diagnostics
    assert "producer_eos=True" in diagnostics
    assert "callback_observed_eos=True" in diagnostics
    assert "callback_stop_raised=True" in diagnostics
    assert "finished_callback_invoked=False" in diagnostics
    assert "natural_finished_callback=False" in diagnostics
    timeout_records = [
        record
        for record in caplog.records
        if "stage=playback_drain" in record.getMessage()
    ]
    assert len(timeout_records) == 1
    assert timeout_records[0].exc_info is not None
    assert any(
        "stage=response_failure" in record.getMessage()
        and record.exc_info is not None
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_stalled_callback_consumption_reports_remaining_pcm(caplog):
    caplog.set_level("INFO", logger="voiceforge.tts.playback")
    FakeRawOutputStream.instances = []

    class StalledDevice(FakeRawOutputStream):
        def start(self) -> None:
            self.started = True
            self.loop.call_soon(self._pump_once)

        def _pump_once(self) -> None:
            outdata = bytearray(8)
            try:
                self.callback(outdata, 4, None, None)
            except FakeCallbackStop:
                self.callback_stop_count += 1
                self.output.extend(outdata)
                self._notify_finished()
            except FakeCallbackAbort:
                self._notify_finished()
            else:
                self.output.extend(outdata)

    async def final_chunk() -> AsyncIterator[AudioChunk]:
        yield pcm(b"\x01\x00" * 10)

    playback = PCMPlayback(
        StalledDevice,
        stall_timeout_seconds=0.02,
        drain_margin_seconds=0.05,
    )
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(playback.play(final_chunk()), timeout=1)

    diagnostics = next(
        record.getMessage()
        for record in caplog.records
        if "stage=playback_timeout" in record.getMessage()
    )
    assert "enqueued_bytes=20" in diagnostics
    assert "consumed_bytes=8" in diagnostics
    assert "queued_bytes=12" in diagnostics
    assert "callback_count=1" in diagnostics
    assert "producer_eos=True" in diagnostics
    assert "callback_observed_eos=True" in diagnostics
    assert "callback_stop_raised=False" in diagnostics
    assert "finished_callback_invoked=False" in diagnostics


@pytest.mark.asyncio
async def test_cancellation_during_drain_aborts_promptly(monkeypatch):
    FakeRawOutputStream.instances = []
    import voiceforge.tts.playback as playback_module

    monkeypatch.setattr(playback_module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(playback_module.sd, "CallbackAbort", FakeCallbackAbort)

    class StoppedWithoutFinish(FakeRawOutputStream):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.callback_stopped = asyncio.Event()

        def _pump(self) -> None:
            if self.closed or self.aborted:
                return
            outdata = bytearray(8)
            try:
                self.callback(outdata, 4, None, None)
            except FakeCallbackStop:
                self.callback_stop_count += 1
                self.output.extend(outdata)
                self.callback_stopped.set()

    playback = PCMPlayback(
        StoppedWithoutFinish,
        stall_timeout_seconds=1,
        drain_margin_seconds=0.1,
    )

    async def final_chunk() -> AsyncIterator[AudioChunk]:
        yield pcm(b"\x01\x00")

    play_task = asyncio.create_task(playback.play(final_chunk()))
    async def stream_created() -> None:
        while not StoppedWithoutFinish.instances:
            await asyncio.sleep(0)

    await asyncio.wait_for(stream_created(), timeout=1)
    await asyncio.wait_for(
        StoppedWithoutFinish.instances[0].callback_stopped.wait(),
        timeout=1,
    )
    await playback.cancel()

    with pytest.raises(asyncio.CancelledError):
        await play_task
    stream = StoppedWithoutFinish.instances[0]
    assert stream.aborted
    assert stream.closed
    assert b"\x01\x00" in stream.output


@pytest.mark.asyncio
async def test_new_playback_aborts_previous_and_prevents_stale_audio(
    fake_playback,
):
    first_started = asyncio.Event()
    wait_forever = asyncio.Event()

    async def old_chunks() -> AsyncIterator[AudioChunk]:
        yield pcm(b"\xa1\x00")
        first_started.set()
        await wait_forever.wait()

    old_task = asyncio.create_task(fake_playback.play(old_chunks()))
    await asyncio.wait_for(first_started.wait(), timeout=0.2)
    await fake_playback.play(chunks(pcm(b"\xb1\x00")))

    with pytest.raises(asyncio.CancelledError):
        await old_task
    assert FakeRawOutputStream.instances[0].aborted
    assert FakeRawOutputStream.instances[0].closed
    assert b"\xb1\x00" in FakeRawOutputStream.instances[1].output


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_method", ["cancel", "interrupt"])
async def test_streaming_player_cancels_both_synthesis_and_playback(
    fake_playback, cancel_method
):
    class FakeResponseStreamer:
        def __init__(self) -> None:
            self.cancelled = False
            self.started = asyncio.Event()

        def stream_response(self, text: str) -> AsyncIterator[AudioChunk]:
            return self._stream(text)

        async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            yield pcm(b"\x01\x00")
            self.started.set()
            await asyncio.Event().wait()

        async def cancel(self) -> None:
            self.cancelled = True

    response_streamer = FakeResponseStreamer()
    player = StreamingResponsePlayer(response_streamer, fake_playback)
    speak_task = asyncio.create_task(player.speak("response"))
    await asyncio.wait_for(response_streamer.started.wait(), timeout=0.2)
    await getattr(player, cancel_method)()

    with pytest.raises(asyncio.CancelledError):
        await speak_task
    assert response_streamer.cancelled
    assert FakeRawOutputStream.instances[0].aborted


@pytest.mark.asyncio
async def test_streaming_player_shutdown_closes_active_playback(fake_playback):
    class EndlessResponseStreamer:
        def stream_response(self, text: str) -> AsyncIterator[AudioChunk]:
            del text
            return self._stream()

        async def _stream(self) -> AsyncIterator[AudioChunk]:
            yield pcm(b"\x01\x00")
            await asyncio.Event().wait()

        async def cancel(self) -> None:
            return None

    player = StreamingResponsePlayer(
        EndlessResponseStreamer(),  # type: ignore[arg-type]
        fake_playback,
    )
    speak_task = asyncio.create_task(player.speak("response"))
    await asyncio.sleep(0)
    await player.shutdown()

    with pytest.raises(asyncio.CancelledError):
        await speak_task
    assert FakeRawOutputStream.instances[0].aborted


@pytest.fixture
async def integrated_player(monkeypatch):
    import voiceforge.tts.playback as playback_module

    FakeRawOutputStream.instances = []
    monkeypatch.setattr(playback_module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(playback_module.sd, "CallbackAbort", FakeCallbackAbort)
    devices = asyncio.Queue()

    class ManualOutputStream(FakeRawOutputStream):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.draining = asyncio.Event()
            self.fail_cleanup = False

        def start(self) -> None:
            self.started = True
            devices.put_nowait(self)

        def pump(self) -> None:
            outdata = bytearray(8)
            try:
                self.callback(outdata, 4, None, None)
            except FakeCallbackStop:
                self.callback_stop_count += 1
                self.output.extend(outdata)
                self._notify_finished()
            except FakeCallbackAbort:
                return
            else:
                self.output.extend(outdata)

        def abort(self) -> None:
            super().abort()
            if self.fail_cleanup:
                raise OSError("fake device abort failed")

        def close(self) -> None:
            super().close()
            if self.fail_cleanup:
                raise OSError("fake device close failed")

    class ObservedPlayback(PCMPlayback):
        async def _wait_for_drain(self, session, output_stream) -> None:
            output_stream.draining.set()
            await super()._wait_for_drain(session, output_stream)

    class ControlledProvider:
        def __init__(self) -> None:
            self.waiting = {text: asyncio.Event() for text in ("A", "B")}
            self.cancelled = {text: asyncio.Event() for text in ("A", "B")}
            self.closed = {text: asyncio.Event() for text in ("A", "B")}
            self.release_b = asyncio.Event()
            self.fail_cleanup = False
            self.late_audio_attempted = asyncio.Event()

        async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
            try:
                yield pcm(
                    b"\xa1\x00" * 4 + b"\xa2\x00" * 2
                    if text == "A" else b"\xb1\x00" * 3
                )
                self.waiting[text].set()
                try:
                    if text == "A":
                        await asyncio.Event().wait()
                    else:
                        await self.release_b.wait()
                except asyncio.CancelledError:
                    self.cancelled[text].set()
                    self.late_audio_attempted.set()
                    yield pcm(b"\xa3\x00")
                    raise
                if text == "B":
                    yield pcm(b"\xb2\x00")
            finally:
                self.closed[text].set()
                if self.fail_cleanup:
                    raise RuntimeError("fake synthesis cleanup failed")

    provider = ControlledProvider()
    playback = ObservedPlayback(
        output_stream_factory=ManualOutputStream,
        stall_timeout_seconds=0.5,
        drain_margin_seconds=0.5,
    )
    player = StreamingResponsePlayer(
        LLMResponseAudioStreamer(
            TTSStreamOrchestrator(provider, cancellation_timeout_seconds=0.2)
        ),
        playback,
    )
    loop = asyncio.get_running_loop()
    unhandled = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        yield player, provider, devices
    finally:
        try:
            await asyncio.wait_for(player.shutdown(), timeout=1)
        finally:
            loop.set_exception_handler(previous_handler)
        assert unhandled == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_same_player_supersession_cancels_only_old_response(
    integrated_player, cleanup_fails,
):
    player, provider, devices = integrated_player
    tasks = []
    try:
        task_a = asyncio.create_task(player.speak("A"))
        tasks.append(task_a)
        device_a = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["A"].wait(), timeout=1)
        device_a.pump()
        assert device_a.active
        assert device_a.output == b"\xa1\x00" * 4
        output_before_supersession = bytes(device_a.output)
        device_a.fail_cleanup = cleanup_fails

        task_b = asyncio.create_task(player.speak("B"))
        tasks.append(task_b)
        device_b = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["B"].wait(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task_a, timeout=1)
        await asyncio.wait_for(provider.closed["A"].wait(), timeout=1)
        assert provider.cancelled["A"].is_set()
        assert provider.late_audio_attempted.is_set()
        assert device_a.aborted and device_a.closed

        device_a.pump()
        assert bytes(device_a.output) == output_before_supersession
        assert not task_b.done()
        assert device_b.active
        assert not provider.cancelled["B"].is_set()
        device_b.pump()
        assert device_b.output == b"\xb1\x00" * 3 + b"\x00\x00"

        provider.release_b.set()
        await asyncio.wait_for(device_b.draining.wait(), timeout=1)
        device_b.pump()
        await asyncio.wait_for(task_b, timeout=1)
        assert device_b.output == (
            b"\xb1\x00" * 3 + b"\x00\x00"
            + b"\xb2\x00" + b"\x00\x00" * 3
        )
        assert device_b.callback_stop_count == 1
        assert device_b.finished_callback_count == 1
        assert device_b.closed and not device_b.aborted
        assert provider.closed["B"].is_set()
        assert not provider.cancelled["B"].is_set()
    finally:
        await asyncio.wait_for(player.shutdown(), timeout=1)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["interrupt", "cancel", "shutdown"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_integrated_player_repeated_cancellation_during_playback(
    integrated_player, operation, cleanup_fails, caplog
):
    player, provider, devices = integrated_player
    task = asyncio.create_task(player.speak("A"))
    try:
        device = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["A"].wait(), timeout=1)
        device.pump()
        output_before_cancel = bytes(device.output)
        assert device.active
        device.fail_cleanup = cleanup_fails
        provider.fail_cleanup = cleanup_fails

        await asyncio.wait_for(
            asyncio.gather(
                getattr(player, operation)(),
                getattr(player, operation)(),
            ),
            timeout=1,
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        await asyncio.wait_for(provider.closed["A"].wait(), timeout=1)
        await asyncio.wait_for(
            asyncio.gather(
                getattr(player, operation)(),
                getattr(player, operation)(),
            ),
            timeout=1,
        )

        assert provider.cancelled["A"].is_set()
        assert provider.late_audio_attempted.is_set()
        assert device.aborted and device.closed
        device.pump()
        assert bytes(device.output) == output_before_cancel
        if cleanup_fails:
            assert "fake device abort failed" in caplog.text
            assert "fake device close failed" in caplog.text
            assert "TTS provider stream cleanup failed" in caplog.text
    finally:
        await asyncio.wait_for(player.shutdown(), timeout=1)
        if not task.done():
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), timeout=1
        )


@pytest.fixture
def pipeline_audio(integrated_player, monkeypatch):
    import voiceforge.voice_pipeline as pipeline

    player, provider, devices = integrated_player
    playback = player._playback
    monkeypatch.setattr(pipeline, "AzureSpeechTTSProvider", lambda: provider)
    monkeypatch.setattr(
        pipeline,
        "PCMPlayback",
        lambda: type(playback)(
            output_stream_factory=playback._output_stream_factory,
            stall_timeout_seconds=0.5,
            drain_margin_seconds=0.5,
        ),
    )
    return pipeline, provider, devices, StreamingInterruptionHandle()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["synthesis", "drain"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_pipeline_external_interruption_stops_synthesis_and_playback(
    pipeline_audio, stage, cleanup_fails, caplog
):
    pipeline, provider, devices, handle = pipeline_audio
    assert not handle.interrupt()
    task = asyncio.create_task(
        pipeline.speak_streaming_response("B", interruption_handle=handle)
    )
    try:
        device = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["B"].wait(), timeout=1)
        if stage == "drain":
            provider.release_b.set()
            await asyncio.wait_for(device.draining.wait(), timeout=1)
        else:
            device.pump()
        output_before_interrupt = bytes(device.output)
        device.fail_cleanup = cleanup_fails
        provider.fail_cleanup = cleanup_fails

        assert await asyncio.wait_for(
            asyncio.to_thread(handle.interrupt), timeout=1
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert device.aborted and device.closed
        device.pump()
        assert bytes(device.output) == output_before_interrupt
        assert provider.closed["B"].is_set()
        assert provider.cancelled["B"].is_set() == (stage == "synthesis")
        assert not await asyncio.wait_for(
            asyncio.to_thread(handle.interrupt), timeout=1
        )
        if cleanup_fails:
            assert "fake device abort failed" in caplog.text
    finally:
        handle.interrupt()
        if not task.done():
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), timeout=1
        )


@pytest.mark.asyncio
async def test_pipeline_supersession_preserves_new_handle_until_completion(
    pipeline_audio,
):
    pipeline, provider, devices, handle = pipeline_audio
    tasks = []
    try:
        task_a = asyncio.create_task(
            pipeline.speak_streaming_response("A", interruption_handle=handle)
        )
        tasks.append(task_a)
        device_a = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["A"].wait(), timeout=1)
        device_a.pump()
        previous_output = bytes(device_a.output)
        task_b = asyncio.create_task(
            pipeline.speak_streaming_response("B", interruption_handle=handle)
        )
        tasks.append(task_b)
        device_b = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["B"].wait(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task_a, timeout=1)
        assert provider.cancelled["A"].is_set()
        assert device_a.aborted and device_a.closed
        device_a.pump()
        assert bytes(device_a.output) == previous_output
        assert device_b.active
        assert not task_b.done()

        # A's final unregister must leave B externally interruptible.
        assert await asyncio.wait_for(
            asyncio.to_thread(handle.interrupt), timeout=1
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task_b, timeout=1)
        assert provider.cancelled["B"].is_set()
        assert device_b.aborted and device_b.closed
        assert not handle.interrupt()
    finally:
        handle.interrupt()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=1
        )


@pytest.mark.asyncio
async def test_pipeline_natural_completion_releases_interruption_handle(
    pipeline_audio,
):
    pipeline, provider, devices, handle = pipeline_audio
    task = asyncio.create_task(
        pipeline.speak_streaming_response("B", interruption_handle=handle)
    )
    try:
        device = await asyncio.wait_for(devices.get(), timeout=1)
        await asyncio.wait_for(provider.waiting["B"].wait(), timeout=1)
        provider.release_b.set()
        await asyncio.wait_for(device.draining.wait(), timeout=1)
        device.pump()
        await asyncio.wait_for(task, timeout=1)
        assert device.output == b"\xb1\x00" * 3 + b"\xb2\x00"
        assert device.callback_stop_count == 1
        assert device.finished_callback_count == 1
        assert device.closed and not device.aborted
        assert not handle.interrupt()
    finally:
        handle.interrupt()
        if not task.done():
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), timeout=1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("audible_confirmation", ["y", "n"])
async def test_manual_harness_cancellation_and_operator_verdict_with_fakes(
    fake_playback, monkeypatch, caplog, audible_confirmation,
):
    import builtins
    import logging
    import sys
    import threading
    from types import SimpleNamespace

    import manual_azure_interruption as manual
    import voiceforge.tts.azure_speech_adapter as adapter
    import voiceforge.tts.playback as playback_module

    caplog.set_level(logging.INFO, logger="voiceforge.tts")
    output_started = threading.Event()
    confirmation_ready = threading.Event()
    provider_closed = asyncio.Event()
    enter_sent = threading.Event()
    real_print = builtins.print

    class Device(FakeRawOutputStream):
        def _pump(self):
            super()._pump()
            if self.output:
                output_started.set()

    class Provider:
        async def stream(self, _text):
            try:
                yield pcm(b"\x01\x00" * 100)
                await asyncio.Event().wait()
            finally:
                provider_closed.set()
                logger = logging.getLogger("voiceforge.tts.azure_speech_adapter")
                logger.info("Azure Speech stop returned (fake)")
                logger.info("Azure Speech worker stopped (fake)")

    def key_available():
        if threading.current_thread().name == "manual-tts-enter-control":
            return output_started.is_set() and not enter_sent.is_set()
        return confirmation_ready.is_set()

    def read_key():
        if threading.current_thread().name == "manual-tts-enter-control":
            enter_sent.set()
            return "\r"
        confirmation_ready.clear()
        return audible_confirmation

    def print_and_enable_confirmation(*args, **kwargs):
        if args and str(args[0]).startswith("Did audio stop promptly"):
            confirmation_ready.set()
        real_print(*args, **kwargs)

    monkeypatch.setitem(
        sys.modules, "msvcrt",
        SimpleNamespace(kbhit=key_available, getwch=read_key),
    )
    monkeypatch.setattr(playback_module.sd, "RawOutputStream", Device)
    monkeypatch.setattr(adapter, "AzureSpeechTTSProvider", Provider)
    monkeypatch.setattr(manual, "OBSERVATION_SECONDS", 0)
    monkeypatch.setattr(builtins, "print", print_and_enable_confirmation)

    if audible_confirmation == "y":
        await asyncio.wait_for(manual.verify(), timeout=3)
    else:
        with pytest.raises(RuntimeError, match="Operator reported"):
            await asyncio.wait_for(manual.verify(), timeout=3)
    assert provider_closed.is_set()
    device = FakeRawOutputStream.instances[0]
    assert device.aborted and device.closed
    assert not any(
        thread.name == "manual-tts-enter-control" for thread in threading.enumerate()
    )
