import asyncio
import threading
from types import SimpleNamespace

import pytest

from voiceforge.tts import (
    AudioChunk,
    TTSCancelledError,
    TTSSynthesisError,
)
import voiceforge.tts.azure_speech_adapter as azure_adapter


class FakeSignal:
    def __init__(self):
        self.callback = None
        self.disconnect_all_calls = 0

    def connect(self, callback):
        self.callback = callback

    def disconnect_all(self):
        self.disconnect_all_calls += 1
        self.callback = None

    def emit(self, result):
        assert self.callback is not None
        self.callback(SimpleNamespace(result=result))


class FakeSpeechConfig:
    def __init__(self, subscription, region):
        self.subscription = subscription
        self.region = region
        self.output_format = None
        self.speech_synthesis_voice_name = None

    def set_speech_synthesis_output_format(self, output_format):
        self.output_format = output_format


class FakeSynthesisFuture:
    def __init__(self, result):
        self.result = result

    def get(self):
        return self.result


class FakeSynthesizer:
    instances = []
    events = ()
    result_reason = None
    failure = None
    emit_audio = True
    first_chunk_emitted = None
    finish_synthesis = None
    stop_requested = None

    def __init__(self, speech_config, audio_config):
        self.speech_config = speech_config
        self.audio_config = audio_config
        self.synthesis_started = FakeSignal()
        self.synthesizing = FakeSignal()
        self.synthesis_completed = FakeSignal()
        self.synthesis_canceled = FakeSignal()
        self.started_text = None
        self.stopped = False
        self.stop_calls = 0
        type(self).instances.append(self)

    def start_speaking_text_async(self, text):
        self.started_text = text
        if type(self).failure is not None:
            return FakeFailureFuture(type(self).failure)
        if type(self).result_reason == azure_adapter.speechsdk.ResultReason.Canceled:
            result = SimpleNamespace(
                reason=type(self).result_reason,
                cancellation_details=SimpleNamespace(
                    reason=azure_adapter.speechsdk.CancellationReason.CancelledByUser
                ),
            )
            self.synthesis_canceled.emit(result)
            return FakeSynthesisFuture(result)
        if (
            type(self).result_reason
            != azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ):
            return FakeSynthesisFuture(SimpleNamespace(
                reason=type(self).result_reason
            ))

        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        if type(self).emit_audio:
            self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    def stop_speaking_async(self):
        self.stopped = True
        self.stop_calls += 1
        if type(self).stop_requested is not None:
            type(self).stop_requested.set()
        if type(self).finish_synthesis is not None:
            type(self).finish_synthesis.set()
        return FakeSynthesisFuture(None)


class FakeFailureFuture:
    def __init__(self, failure):
        self.failure = failure

    def get(self):
        raise self.failure


@pytest.fixture
def fake_sdk(monkeypatch):
    FakeSynthesizer.instances = []
    FakeSynthesizer.events = ()
    FakeSynthesizer.result_reason = (
        azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
    )
    FakeSynthesizer.failure = None
    FakeSynthesizer.emit_audio = True
    FakeSynthesizer.first_chunk_emitted = None
    FakeSynthesizer.finish_synthesis = None
    FakeSynthesizer.stop_requested = None

    monkeypatch.setattr(azure_adapter.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(
        azure_adapter.speechsdk, "SpeechSynthesizer", FakeSynthesizer
    )
    return FakeSynthesizer


@pytest.fixture
def provider():
    return azure_adapter.AzureSpeechTTSProvider(
        azure_adapter.AzureSpeechTTSConfig(
            subscription_key="not-a-real-key",
            region="unit-test-region",
            voice="en-IN-NeerjaNeural",
            output_format="Raw16Khz16BitMonoPcm",
        )
    )


@pytest.mark.asyncio
async def test_azure_synthesis_returns_chunks_without_playback(
    fake_sdk, provider, monkeypatch
):
    def start_and_emit(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00\x01\x00"))
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_and_emit)
    chunks = [chunk async for chunk in provider.stream("Hello")]
    synthesizer = fake_sdk.instances[-1]

    assert chunks == [
        AudioChunk(
            pcm_data=b"\x00\x00\x01\x00",
            sample_rate_hz=16_000,
            channel_count=1,
            sample_width_bytes=2,
        )
    ]
    assert synthesizer.started_text == "Hello"
    assert synthesizer.audio_config is None
    assert synthesizer.speech_config.subscription == "not-a-real-key"
    assert synthesizer.speech_config.region == "unit-test-region"
    assert synthesizer.speech_config.speech_synthesis_voice_name == (
        "en-IN-NeerjaNeural"
    )
    assert synthesizer.speech_config.output_format == (
        azure_adapter.speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm
    )
    assert synthesizer.synthesis_started.disconnect_all_calls == 1
    assert synthesizer.synthesizing.disconnect_all_calls == 1
    assert synthesizer.synthesis_completed.disconnect_all_calls == 1
    assert synthesizer.synthesis_canceled.disconnect_all_calls == 1


@pytest.mark.asyncio
async def test_audio_events_are_yielded_before_synthesis_completes(
    fake_sdk, provider, monkeypatch
):
    finish_synthesis = threading.Event()
    fake_sdk.finish_synthesis = finish_synthesis

    def start_and_wait(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        if not finish_synthesis.wait(timeout=2):
            raise RuntimeError("test synthesis timed out")
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x01\x00"))
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_and_wait)

    async def run():
        iterator = provider.stream("Incremental")
        first = await asyncio.wait_for(anext(iterator), timeout=1)
        assert not finish_synthesis.is_set()
        finish_synthesis.set()
        second = await asyncio.wait_for(anext(iterator), timeout=1)
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)
        return first, second

    first, second = await run()

    assert [first.pcm_data, second.pcm_data] == [b"\x00\x00", b"\x01\x00"]


@pytest.mark.asyncio
async def test_sdk_synthesis_error_is_sanitized(fake_sdk, provider, caplog):
    fake_sdk.failure = RuntimeError("private text and credential data")

    with pytest.raises(
        TTSSynthesisError, match="Azure Speech synthesis could not be started"
    ):
        _ = [chunk async for chunk in provider.stream("private customer text")]

    assert "private text" not in caplog.text
    assert "credential data" not in caplog.text


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_synthesis_error(
    fake_sdk, provider, monkeypatch
):
    fake_sdk.failure = RuntimeError("original sdk failure")

    async def fail_cleanup(synthesizer, worker):
        del synthesizer, worker
        raise AttributeError("cleanup is unsupported")

    monkeypatch.setattr(provider, "_stop_and_wait", fail_cleanup)

    with pytest.raises(TTSSynthesisError, match="could not be started"):
        _ = [chunk async for chunk in provider.stream("Synthesis failure")]


@pytest.mark.asyncio
async def test_empty_input_is_rejected_before_sdk_use(fake_sdk, provider):
    with pytest.raises(ValueError, match="must not be empty"):
        _ = [chunk async for chunk in provider.stream(" \t\n")]

    assert fake_sdk.instances == []


def test_invalid_credentials_and_output_format_are_rejected(fake_sdk):
    with pytest.raises(ValueError, match="AZURE_SPEECH_KEY"):
        azure_adapter.AzureSpeechTTSConfig(
            subscription_key="",
            region="test-region",
        )
    with pytest.raises(ValueError, match="raw 16-bit mono PCM"):
        azure_adapter.AzureSpeechTTSConfig(
            subscription_key="not-a-real-key",
            region="test-region",
            output_format="Riff24Khz16BitMonoPcm",
        )
    assert fake_sdk.instances == []


@pytest.mark.asyncio
async def test_sdk_cancellation_is_reported_as_provider_cancellation(
    fake_sdk, provider
):
    fake_sdk.result_reason = azure_adapter.speechsdk.ResultReason.Canceled

    with pytest.raises(TTSCancelledError, match="was cancelled"):
        _ = [chunk async for chunk in provider.stream("Cancel me")]


@pytest.mark.asyncio
async def test_start_result_is_not_mistaken_for_completed_synthesis(
    fake_sdk, provider
):
    fake_sdk.result_reason = (
        azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
    )

    with pytest.raises(TTSSynthesisError, match="did not start"):
        _ = [chunk async for chunk in provider.stream("Start only")]


@pytest.mark.asyncio
async def test_cancellation_event_after_start_is_propagated(
    fake_sdk, provider, monkeypatch
):
    def start_then_cancel(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        self.synthesis_canceled.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.Canceled,
            cancellation_details=SimpleNamespace(
                reason=azure_adapter.speechsdk.CancellationReason.CancelledByUser
            ),
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_then_cancel)
    with pytest.raises(TTSCancelledError, match="was cancelled"):
        _ = [chunk async for chunk in provider.stream("Cancel after start")]


@pytest.mark.asyncio
async def test_consumer_cancellation_stops_azure_synthesis(
    fake_sdk, provider, monkeypatch
):
    stop_requested = threading.Event()
    finish_synthesis = threading.Event()
    fake_sdk.stop_requested = stop_requested
    fake_sdk.finish_synthesis = finish_synthesis

    def start_and_wait(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        finish_synthesis.wait(timeout=2)
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_and_wait)

    async def run():
        iterator = provider.stream("Cancel during streaming")
        first = await asyncio.wait_for(anext(iterator), timeout=1)
        assert first.pcm_data == b"\x00\x00"

        pending = asyncio.create_task(anext(iterator))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        return fake_sdk.instances[-1]

    synthesizer = await run()

    assert synthesizer.stopped
    assert synthesizer.stop_calls == 1
    assert stop_requested.is_set()


@pytest.mark.asyncio
async def test_no_audio_after_success_is_an_error(fake_sdk, provider):
    fake_sdk.emit_audio = False
    with pytest.raises(TTSSynthesisError, match="without returning audio"):
        _ = [chunk async for chunk in provider.stream("No audio")]


def test_environment_loader_reads_project_settings(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AZURE_SPEECH_KEY=unit-test-secret\n"
        "AZURE_SPEECH_REGION=unit-test-region\n"
        "VOICEFORGE_TTS_VOICE=en-IN-NeerjaNeural\n"
        "VOICEFORGE_TTS_OUTPUT_FORMAT=Raw16Khz16BitMonoPcm\n",
        encoding="utf-8",
    )

    config = azure_adapter.AzureSpeechTTSConfig.from_env(env_file)

    assert config.region == "unit-test-region"
    assert config.voice == "en-IN-NeerjaNeural"
    assert config.output_format == "Raw16Khz16BitMonoPcm"
    assert "unit-test-secret" not in repr(config)


@pytest.mark.asyncio
async def test_closing_after_first_chunk_stops_synthesis_once(
    fake_sdk, provider, monkeypatch
):
    stop_requested = threading.Event()
    finish_synthesis = threading.Event()
    fake_sdk.stop_requested = stop_requested
    fake_sdk.finish_synthesis = finish_synthesis

    def start_and_wait(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        finish_synthesis.wait(timeout=2)
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_and_wait)

    iterator = provider.stream("Close after first chunk")
    first = await asyncio.wait_for(anext(iterator), timeout=1)
    await asyncio.wait_for(iterator.aclose(), timeout=1)

    synthesizer = fake_sdk.instances[-1]
    assert first.pcm_data == b"\x00\x00"
    assert synthesizer.stopped
    assert synthesizer.stop_calls == 1
    assert stop_requested.is_set()
    assert synthesizer.synthesizing.disconnect_all_calls == 1


@pytest.mark.asyncio
async def test_worker_shutdown_wait_is_bounded(
    fake_sdk, provider, monkeypatch
):
    worker_release = threading.Event()
    stop_requested = threading.Event()
    fake_sdk.stop_requested = stop_requested
    monkeypatch.setattr(
        azure_adapter, "_WORKER_STOP_TIMEOUT_SECONDS", 0.02
    )

    def start_and_block(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        worker_release.wait(timeout=2)
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(fake_sdk, "start_speaking_text_async", start_and_block)

    iterator = provider.stream("Bounded shutdown")
    try:
        await asyncio.wait_for(anext(iterator), timeout=1)
        await asyncio.wait_for(iterator.aclose(), timeout=0.5)
        assert stop_requested.is_set()
    finally:
        worker_release.set()


@pytest.mark.asyncio
async def test_cancellation_racing_completion_uses_idempotent_cleanup(
    fake_sdk, provider, monkeypatch
):
    worker_release = threading.Event()
    stop_requested = threading.Event()
    fake_sdk.stop_requested = stop_requested

    def start_until_release(self, text):
        self.started_text = text
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x00\x00"))
        worker_release.wait(timeout=2)
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(
        fake_sdk, "start_speaking_text_async", start_until_release
    )
    iterator = provider.stream("Cancel during completion")
    await asyncio.wait_for(anext(iterator), timeout=1)
    pending = asyncio.create_task(anext(iterator))
    await asyncio.sleep(0)
    worker_release.set()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    synthesizer = fake_sdk.instances[-1]
    assert synthesizer.stopped
    assert synthesizer.stop_calls == 1
    assert stop_requested.is_set()
    assert synthesizer.synthesizing.disconnect_all_calls == 1


@pytest.mark.asyncio
async def test_concurrent_streams_keep_audio_and_lifecycle_independent(
    fake_sdk, provider, monkeypatch
):
    releases = {}

    def start_independent_stream(self, text):
        release = threading.Event()
        releases[text] = release
        self.synthesis_started.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))
        first_byte = b"\x10" if text == "first" else b"\x20"
        second_byte = b"\x11" if text == "first" else b"\x21"
        self.synthesizing.emit(SimpleNamespace(audio_data=first_byte + b"\x00"))
        if not release.wait(timeout=2):
            raise RuntimeError("test stream was not released")
        self.synthesizing.emit(SimpleNamespace(audio_data=second_byte + b"\x00"))
        self.synthesis_completed.emit(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
        ))
        return FakeSynthesisFuture(SimpleNamespace(
            reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
        ))

    monkeypatch.setattr(
        fake_sdk, "start_speaking_text_async", start_independent_stream
    )

    iterators = {
        text: provider.stream(text) for text in ("first", "second")
    }
    first_chunks = await asyncio.gather(
        *(anext(iterator) for iterator in iterators.values())
    )
    for release in releases.values():
        release.set()
    remaining_chunks = await asyncio.gather(
        *(
            collect_chunks(iterator)
            for iterator in iterators.values()
        )
    )

    assert [
        [first.pcm_data, *(chunk.pcm_data for chunk in remaining)]
        for first, remaining in zip(first_chunks, remaining_chunks, strict=True)
    ] == [
        [b"\x10\x00", b"\x11\x00"],
        [b"\x20\x00", b"\x21\x00"],
    ]
    assert len(fake_sdk.instances) == 2
    assert all(not synthesizer.stopped for synthesizer in fake_sdk.instances)


async def collect_chunks(iterator):
    return [chunk async for chunk in iterator]
