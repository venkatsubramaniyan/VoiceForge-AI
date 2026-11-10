import asyncio
import threading
from types import SimpleNamespace

import pytest

from voiceforge.tts import (
    AudioChunk,
    TTSSynthesisError,
)
from voiceforge.tts.azure_speech_adapter import (
    AzureSpeechTTSConfig,
    AzureSpeechTTSProvider,
)
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator
import voiceforge.tts.azure_speech_adapter as azure_adapter


class FakeSignal:
    def __init__(self) -> None:
        self.callback = None
        self.disconnect_all_calls = 0

    def connect(self, callback) -> None:
        self.callback = callback

    def disconnect_all(self) -> None:
        self.disconnect_all_calls += 1
        self.callback = None

    def emit(self, result) -> None:
        if self.callback is not None:
            self.callback(SimpleNamespace(result=result))


class FakeSpeechConfig:
    def __init__(self, subscription: str, region: str) -> None:
        self.subscription = subscription
        self.region = region

    def set_speech_synthesis_output_format(self, output_format) -> None:
        self.output_format = output_format


class FakeFuture:
    def __init__(self, result=None) -> None:
        self.result = result

    def get(self):
        return self.result


class FakeSynthesizer:
    instances: list["FakeSynthesizer"] = []
    start_error: Exception | None = None

    def __init__(self, speech_config, audio_config) -> None:
        self.speech_config = speech_config
        self.audio_config = audio_config
        self.synthesis_started = FakeSignal()
        self.synthesizing = FakeSignal()
        self.synthesis_completed = FakeSignal()
        self.synthesis_canceled = FakeSignal()
        self.started_text = ""
        self.stop_requested = threading.Event()
        self.stopped = False
        type(self).instances.append(self)

    def start_speaking_text_async(self, text: str) -> FakeFuture:
        self.started_text = text
        if type(self).start_error is not None:
            raise type(self).start_error
        self.synthesis_started.emit(
            SimpleNamespace(
                reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
            )
        )
        self.synthesizing.emit(SimpleNamespace(audio_data=b"\x10\x00\x11\x00"))
        if text == "request A":
            self.stop_requested.wait(timeout=2)
            self.synthesizing.emit(SimpleNamespace(audio_data=b"\xa0\x00"))
            return self._started_result()
        self.synthesis_completed.emit(
            SimpleNamespace(
                reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioCompleted
            )
        )
        return self._started_result()

    def stop_speaking_async(self) -> FakeFuture:
        self.stopped = True
        self.stop_requested.set()
        return FakeFuture()

    @staticmethod
    def _started_result() -> FakeFuture:
        return FakeFuture(
            SimpleNamespace(
                reason=azure_adapter.speechsdk.ResultReason.SynthesizingAudioStarted
            )
        )


@pytest.fixture
def fake_azure_sdk(monkeypatch):
    FakeSynthesizer.instances = []
    FakeSynthesizer.start_error = None
    monkeypatch.setattr(azure_adapter.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(
        azure_adapter.speechsdk, "SpeechSynthesizer", FakeSynthesizer
    )
    return FakeSynthesizer


@pytest.fixture
def orchestrator():
    provider = AzureSpeechTTSProvider(
        AzureSpeechTTSConfig(
            subscription_key="unit-test-key",
            region="unit-test-region",
            output_format="Raw16Khz16BitMonoPcm",
        )
    )
    return TTSStreamOrchestrator(
        provider,
        cancellation_timeout_seconds=0.25,
    )


@pytest.mark.asyncio
async def test_azure_adapter_through_orchestrator_completes_with_valid_pcm(
    fake_azure_sdk, orchestrator
):
    chunks = [item async for item in orchestrator.stream("complete")]

    assert chunks
    assert all(isinstance(item, AudioChunk) for item in chunks)
    assert all(
        (item.sample_rate_hz, item.channel_count, item.sample_width_bytes)
        == (16_000, 1, 2)
        for item in chunks
    )
    assert all(len(item.pcm_data) % 2 == 0 for item in chunks)
    synthesizer = fake_azure_sdk.instances[0]
    assert synthesizer.started_text == "complete"
    assert synthesizer.audio_config is None
    assert all(
        signal.disconnect_all_calls == 1
        for signal in (
            synthesizer.synthesis_started,
            synthesizer.synthesizing,
            synthesizer.synthesis_completed,
            synthesizer.synthesis_canceled,
        )
    )


@pytest.mark.asyncio
async def test_orchestrator_cancel_stops_active_azure_synthesis(
    fake_azure_sdk, orchestrator
):
    stream = orchestrator.stream("request A")
    first = await asyncio.wait_for(anext(stream), timeout=1)
    assert first.sample_rate_hz == 16_000
    await asyncio.wait_for(orchestrator.cancel(), timeout=1)

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=1)
    synthesizer = fake_azure_sdk.instances[0]
    assert synthesizer.stopped
    assert all(
        signal.disconnect_all_calls == 1
        for signal in (
            synthesizer.synthesis_started,
            synthesizer.synthesizing,
            synthesizer.synthesis_completed,
            synthesizer.synthesis_canceled,
        )
    )


@pytest.mark.asyncio
async def test_new_request_wins_and_old_azure_audio_is_never_emitted(
    fake_azure_sdk, orchestrator
):
    stream_a = orchestrator.stream("request A")
    first_a = await asyncio.wait_for(anext(stream_a), timeout=1)
    pending_a = asyncio.create_task(anext(stream_a))
    await asyncio.sleep(0)

    stream_b = orchestrator.stream("request B")
    chunks_b = [item async for item in stream_b]
    assert chunks_b
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending_a, timeout=1)

    assert first_a.pcm_data == b"\x10\x00\x11\x00"
    assert all(chunk.pcm_data != b"\xa0\x00" for chunk in chunks_b)
    assert [item.started_text for item in fake_azure_sdk.instances] == [
        "request A",
        "request B",
    ]
    assert fake_azure_sdk.instances[0].stopped


@pytest.mark.asyncio
async def test_azure_synthesis_exception_propagates_through_orchestrator(
    fake_azure_sdk, orchestrator
):
    fake_azure_sdk.start_error = RuntimeError("private SDK detail")

    with pytest.raises(TTSSynthesisError, match="could not be started"):
        _ = [item async for item in orchestrator.stream("fail")]

    assert len(fake_azure_sdk.instances) == 1
    synthesizer = fake_azure_sdk.instances[0]
    assert synthesizer.stopped
    assert all(
        signal.disconnect_all_calls == 1
        for signal in (
            synthesizer.synthesis_started,
            synthesizer.synthesizing,
            synthesizer.synthesis_completed,
            synthesizer.synthesis_canceled,
        )
    )
