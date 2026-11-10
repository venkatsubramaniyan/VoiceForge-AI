import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

from test_azure_speech_adapter import FakeSignal, FakeSynthesisFuture, fake_sdk
from test_playback import FakeCallbackAbort, FakeCallbackStop, FakeRawOutputStream
from voiceforge.tts import AudioChunk, LLMResponseAudioStreamer, PCMPlayback, TTSStreamOrchestrator
from voiceforge.tts import azure_speech_adapter as azure
from voiceforge.tts.callback_buffer import CallbackBuffer
from voiceforge.tts.text_preprocessor import Pronunciation, TextPreprocessor


def pcm(value=b"\x01\x00"):
    return AudioChunk(pcm_data=value, sample_rate_hz=24_000, channel_count=1)


async def text(*parts):
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_bounded_orchestrator_applies_backpressure_without_losing_chunks():
    produced = 0
    closed = False

    class Provider:
        async def stream(self, _text):
            nonlocal produced, closed
            try:
                for _ in range(100):
                    produced += 1
                    yield pcm()
            finally:
                closed = True

    orchestrator = TTSStreamOrchestrator(Provider(), queue_chunks=2)
    stream = orchestrator.stream("many")
    first = await anext(stream)
    await asyncio.sleep(0)
    assert 1 <= produced <= 4
    assert orchestrator._active_request.queue.qsize() <= 2
    rest = [chunk async for chunk in stream]
    assert len(rest) == 99 and first == pcm() and closed
    await asyncio.sleep(0)
    assert not orchestrator._owned_tasks


@pytest.mark.asyncio
async def test_cancellation_of_full_orchestrator_queue_closes_producer():
    closed = asyncio.Event()

    class Provider:
        async def stream(self, _text):
            try:
                for _ in range(100):
                    yield pcm()
            finally:
                closed.set()

    orchestrator = TTSStreamOrchestrator(Provider(), queue_chunks=1)
    stream = orchestrator.stream("cancel")
    await anext(stream)
    await asyncio.sleep(0)
    await asyncio.wait_for(orchestrator.cancel(), 1)
    await asyncio.wait_for(closed.wait(), 1)
    assert [item async for item in stream] == []
    assert not orchestrator._owned_tasks


@pytest.mark.asyncio
async def test_callback_bridge_is_bounded_and_reports_overflow():
    bridge = CallbackBuffer(2, "overflow")
    for value in range(1000):
        bridge.publish(str(value))
    assert len(bridge._items) == 1
    assert await bridge.get() == "overflow"


@pytest.mark.asyncio
async def test_segment_spans_counts_normalization_and_timings(caplog):
    caplog.set_level(logging.INFO)
    spoken = []

    class Provider:
        async def stream(self, value):
            spoken.append(value)
            yield pcm(b"\x01\x00" * 4)
            yield pcm(b"\x02\x00" * 2)

    processor = TextPreprocessor(active=True, pronunciations={"LIC": Pronunciation("L I C")})
    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(Provider(), preprocessor=processor))
    source = "  LIC. policy number AB-00123. tail"
    chunks = [item async for item in streamer.stream_text(text(source))]
    assert spoken == ["L I C.", "policy number A B dash zero zero one two three.", "tail"]
    assert [chunk.segment.segment_id for chunk in chunks] == [0, 0, 1, 1, 2, 2]
    assert [chunk.segment.sample_offset for chunk in chunks] == [0, 4, 0, 4, 0, 4]
    for chunk in chunks:
        meta = chunk.segment
        assert source[meta.text_start:meta.text_end] in [
            "LIC.", "policy number AB-00123.", "tail",
        ]
        assert meta.first_pcm_at >= meta.tts_started_at
    records = [rec.message for rec in caplog.records if "stage=segment_end" in rec.message]
    assert len(records) == 3 and all("sample_count=6" in rec for rec in records)
    assert all("audio_seconds=0.000250" in rec for rec in records)
    assert source not in caplog.text and "AB-00123" not in caplog.text


@pytest.mark.asyncio
async def test_many_segments_remain_ordered_and_sequential():
    spoken = []

    class Provider:
        async def stream(self, value):
            spoken.append(value)
            yield pcm()

    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(Provider()))
    chunks = [item async for item in streamer.stream_text(text("Yes. " * 200))]
    assert spoken == ["Yes."] * 200
    assert [chunk.segment.segment_id for chunk in chunks] == list(range(200))


@pytest.mark.asyncio
async def test_azure_deadline_stops_abandoned_synthesis(fake_sdk, monkeypatch):
    def start(self, value):
        self.started_text = value
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure.speechsdk.ResultReason.SynthesizingAudioStarted,
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start)
    provider = azure.AzureSpeechTTSProvider(azure.AzureSpeechTTSConfig(
        subscription_key="fake", region="fake", timeout_seconds=0.02,
    ))
    with pytest.raises(azure.TTSSynthesisError, match="deadline"):
        await asyncio.wait_for(anext(provider.stream("deadline")), 1)
    assert fake_sdk.instances[-1].stop_calls == 1


@pytest.mark.asyncio
async def test_completion_event_does_not_skip_stopping_stuck_start_worker(fake_sdk, monkeypatch):
    release = threading.Event()
    fake_sdk.finish_synthesis = release

    def start(self, value):
        self.synthesis_started.emit(SimpleNamespace())
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x01\x00"))
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure.speechsdk.ResultReason.SynthesizingAudioCompleted,
        ))
        release.wait(1)
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure.speechsdk.ResultReason.SynthesizingAudioStarted,
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start)
    provider = azure.AzureSpeechTTSProvider(azure.AzureSpeechTTSConfig(
        subscription_key="fake", region="fake", timeout_seconds=0.02,
    ))
    try:
        with pytest.raises(azure.TTSSynthesisError, match="deadline"):
            _ = [item async for item in provider.stream("stuck start")]
        assert fake_sdk.instances[-1].stop_calls == 1
    finally:
        release.set()


@pytest.mark.asyncio
async def test_azure_overflow_is_failure_not_truncated_success(fake_sdk, monkeypatch):
    emitted = threading.Event()

    original_get = CallbackBuffer.get

    async def held_get(self):
        assert await asyncio.to_thread(emitted.wait, 1)
        return await original_get(self)

    monkeypatch.setattr(CallbackBuffer, "get", held_get)

    def start(self, value):
        for _ in range(100):
            self.synthesizing.emit(SimpleNamespace(audio_data=b"\x01\x00"))
        emitted.set()
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure.speechsdk.ResultReason.SynthesizingAudioStarted,
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start)
    provider = azure.AzureSpeechTTSProvider(azure.AzureSpeechTTSConfig(
        subscription_key="fake", region="fake", queue_chunks=2, timeout_seconds=1,
    ))
    with pytest.raises(azure.TTSSynthesisError, match="overflow"):
        _ = [item async for item in provider.stream("overflow")]
    assert fake_sdk.instances[-1].stopped


@pytest.mark.asyncio
async def test_azure_ssml_and_real_boundary_metadata(fake_sdk, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    original_init = fake_sdk.__init__
    original_start = fake_sdk.start_speaking_text_async

    def init(self, **kwargs):
        original_init(self, **kwargs)
        self.synthesis_word_boundary = FakeSignal()

    def ssml_start(self, value):
        self.synthesis_word_boundary.callback(SimpleNamespace(
            text_offset=0, word_length=4, audio_offset=2_500_000,
            boundary_type="Word",
        ))
        return original_start(self, value)

    monkeypatch.setattr(fake_sdk, "__init__", init)
    monkeypatch.setattr(fake_sdk, "start_speaking_ssml_async", ssml_start, raising=False)
    provider = azure.AzureSpeechTTSProvider(azure.AzureSpeechTTSConfig(
        subscription_key="fake", region="fake", use_ssml=True,
    ))
    processor = TextPreprocessor(active=True, pronunciations={"Name": Pronunciation("Naym", "neim")})
    orchestrator = TTSStreamOrchestrator(provider, preprocessor=processor)
    streamer = LLMResponseAudioStreamer(orchestrator)
    chunks = [item async for item in streamer.stream_text(text("<audio/> Name. "))]
    assert len(chunks) == 1
    synth = fake_sdk.instances[-1]
    assert "&lt;audio/&gt;" in synth.started_text
    assert "<phoneme" in synth.started_text
    records = [rec for rec in caplog.records if hasattr(rec, "word_boundary")]
    assert len(records) == 1
    assert records[0].word_boundary.audio_offset_seconds == 0.25
    assert records[0].segment_key == (
        chunks[0].segment.response_id, chunks[0].segment.segment_id,
    )
    assert synth.synthesis_word_boundary.disconnect_all_calls == 1
    assert "<audio/> Name" not in caplog.text


@pytest.fixture
def device_errors(monkeypatch):
    import voiceforge.tts.playback as module
    FakeRawOutputStream.instances = []
    monkeypatch.setattr(module.sd, "CallbackStop", FakeCallbackStop)
    monkeypatch.setattr(module.sd, "CallbackAbort", FakeCallbackAbort)


@pytest.mark.asyncio
async def test_playback_buffer_bound_exact_audio_and_alignment(device_errors, caplog):
    caplog.set_level(logging.INFO)
    peak = 0
    playback = None

    class Device(FakeRawOutputStream):
        def _pump(self):
            nonlocal peak
            peak = max(peak, len(playback._active_session.buffer))
            super()._pump()

    class Provider:
        async def stream(self, _text):
            yield pcm(b"\x01\x00" * 100)

    playback = PCMPlayback(Device, max_buffer_bytes=16, stall_timeout_seconds=1)
    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(Provider()))
    await asyncio.wait_for(playback.play(streamer.stream_text(text("One. Two. "))), 2)
    device = Device.instances[-1]
    assert peak <= 16
    assert device.output[:400] == b"\x01\x00" * 200
    assert device.closed and not device.aborted
    assert caplog.text.count("stage=segment_enqueue ") == 2
    assert caplog.text.count("stage=segment_playback_start ") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_backpressure_stall_or_cancel_releases_device(device_errors, cancel):
    started = asyncio.Event()

    class StalledDevice(FakeRawOutputStream):
        def start(self):
            self.started = True
            started.set()

    async def source():
        yield pcm(b"\x01\x00" * 100)

    playback = PCMPlayback(StalledDevice, max_buffer_bytes=8, stall_timeout_seconds=0.02)
    task = asyncio.create_task(playback.play(source()))
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await asyncio.wait_for(task, 1)
    device = StalledDevice.instances[-1]
    assert device.aborted and device.closed
    assert playback._active_session is None


@pytest.mark.asyncio
async def test_device_failure_cancels_pending_text_read_and_closes_source(device_errors):
    source_closed = asyncio.Event()
    waiting = asyncio.Event()

    class BrokenDevice(FakeRawOutputStream):
        def _pump(self):
            try:
                self.callback(bytearray(3), 4, None, None)
            except FakeCallbackAbort:
                self._notify_finished()

    class Provider:
        async def stream(self, _value):
            yield pcm()

    async def source():
        try:
            yield "First. "
            waiting.set()
            await asyncio.Event().wait()
        finally:
            source_closed.set()

    playback = PCMPlayback(BrokenDevice)
    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(Provider()))
    from voiceforge.tts import StreamingResponsePlayer
    player = StreamingResponsePlayer(streamer, playback)
    with pytest.raises(RuntimeError, match="device callback failed"):
        await asyncio.wait_for(player.speak_text(source()), 1)
    assert source_closed.is_set()
    assert BrokenDevice.instances[-1].closed


@pytest.mark.asyncio
async def test_normalized_first_audio_reaches_device_before_upstream_completion(device_errors):
    output = asyncio.Event()
    release = asyncio.Event()
    complete = asyncio.Event()
    closed = asyncio.Event()
    spoken = []

    class Device(FakeRawOutputStream):
        def _pump(self):
            super()._pump()
            if self.output:
                output.set()

    class Provider:
        async def stream(self, value):
            spoken.append(value)
            yield pcm()

    async def source():
        try:
            yield "Pay ₹1,250.50. "
            await release.wait()
            yield "policy number AB-00123."
            complete.set()
        finally:
            closed.set()

    streamer = LLMResponseAudioStreamer(TTSStreamOrchestrator(
        Provider(), preprocessor=TextPreprocessor(active=True),
    ))
    from voiceforge.tts import StreamingResponsePlayer
    player = StreamingResponsePlayer(streamer, PCMPlayback(Device))
    task = asyncio.create_task(player.speak_text(source()))
    try:
        await asyncio.wait_for(output.wait(), 1)
        assert not complete.is_set()
        assert spoken == ["Pay one thousand two hundred fifty rupees and fifty paise."]
        release.set()
        await asyncio.wait_for(task, 1)
        assert spoken[-1] == "policy number A B dash zero zero one two three."
        assert closed.is_set() and complete.is_set()
        assert len(Device.instances) == 1
        assert Device.instances[0].closed and not Device.instances[0].aborted
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
