import asyncio
import threading
from types import SimpleNamespace

import pytest

import voiceforge.voice_pipeline as pipeline
from voiceforge.tts import StreamingInterruptionHandle


class FakeOpenAI:
    def __init__(self, **_kwargs) -> None:
        self.responses = self

    def create(self, **_kwargs):
        return SimpleNamespace(output_text="Assistant response")


class FakeSpeechConfig:
    def __init__(self, **_kwargs) -> None:
        self.speech_synthesis_voice_name = None


class FakeSpeechSynthesizer:
    def __init__(self, **kwargs) -> None:
        self.audio_config = kwargs.get("audio_config")
        self.spoken_text = None

    def speak_text_async(self, text):
        self.spoken_text = text
        return SimpleNamespace(
            get=lambda: SimpleNamespace(
                reason=pipeline.speechsdk.ResultReason.SynthesizingAudioCompleted
            )
        )


@pytest.fixture
def fake_pipeline_clients(monkeypatch):
    synthesizers = []

    def create_synthesizer(**kwargs):
        synthesizer = FakeSpeechSynthesizer(**kwargs)
        synthesizers.append(synthesizer)
        return synthesizer

    monkeypatch.setattr(pipeline, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(pipeline, "load_dotenv", lambda: None)
    monkeypatch.setattr(pipeline, "dotenv_values", lambda _path: {})
    monkeypatch.setattr(pipeline.speechsdk, "SpeechConfig", FakeSpeechConfig)
    monkeypatch.setattr(
        pipeline.speechsdk, "SpeechSynthesizer", create_synthesizer
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fake")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "fake-deployment")
    monkeypatch.setenv("AZURE_SPEECH_KEY", "fake")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "fake-region")
    return synthesizers


def test_legacy_mode_remains_default_and_uses_legacy_speaker(
    fake_pipeline_clients, monkeypatch
):
    monkeypatch.delenv("VOICEFORGE_TTS_OUTPUT_MODE", raising=False)

    assert pipeline.process_customer_request("customer request")

    assert len(fake_pipeline_clients) == 1
    assert fake_pipeline_clients[0].spoken_text == "Assistant response"
    assert fake_pipeline_clients[0].audio_config is not None


def test_streaming_mode_uses_streaming_bridge_not_legacy_synthesizer(
    fake_pipeline_clients, monkeypatch
):
    called = []
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "streaming")
    monkeypatch.setattr(
        pipeline,
        "run_streaming_response",
        lambda text: called.append(text),
    )

    assert pipeline.process_customer_request("customer request")

    assert called == ["Assistant response"]
    assert fake_pipeline_clients == []


def test_invalid_output_mode_fails_explicitly(fake_pipeline_clients, monkeypatch):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "other")

    assert not pipeline.process_customer_request("customer request")
    assert fake_pipeline_clients == []


def test_sync_bridge_refuses_to_start_inside_running_event_loop(monkeypatch):
    called = []

    async def should_not_run(_text):
        called.append(True)

    monkeypatch.setattr(pipeline, "speak_streaming_response", should_not_run)

    async def run():
        with pytest.raises(RuntimeError, match="active event loop"):
            pipeline.run_streaming_response("response")

    asyncio.run(run())
    assert called == []


def test_sync_bridge_runs_managed_coroutine_outside_event_loop(monkeypatch):
    async def speak(text):
        return f"played:{text}"

    monkeypatch.setattr(pipeline, "speak_streaming_response", speak)

    assert pipeline.run_streaming_response("response") == "played:response"


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_external_thread_interrupts_sync_bridge_on_owner_loop(
    monkeypatch, cleanup_fails, caplog
):
    handle = StreamingInterruptionHandle()
    started = threading.Event()
    cancelled = threading.Event()
    cleaned = threading.Event()
    thread_ids = []
    interruptions = []
    worker_errors = []

    class FakePlayer:
        def __init__(self, *_args):
            pass

        async def speak(self, _text):
            thread_ids.append(threading.get_ident())
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                thread_ids.append(threading.get_ident())
                cancelled.set()
                raise

        async def shutdown(self):
            thread_ids.append(threading.get_ident())
            cleaned.set()
            if cleanup_fails:
                raise OSError("fake pipeline shutdown failed")

    monkeypatch.setattr(pipeline, "AzureSpeechTTSProvider", lambda: object())
    monkeypatch.setattr(pipeline, "StreamingResponsePlayer", FakePlayer)

    def interrupt_from_thread():
        try:
            assert started.wait(timeout=2)
            interruptions.extend(handle.interrupt() for _ in range(3))
        except BaseException as error:
            worker_errors.append(error)

    assert not handle.interrupt()
    worker = threading.Thread(target=interrupt_from_thread)
    worker.start()
    try:
        with pytest.raises(asyncio.CancelledError):
            pipeline.run_streaming_response("response", interruption_handle=handle)
    finally:
        worker.join(timeout=3)
    assert not worker.is_alive()
    assert worker_errors == []
    assert interruptions == [True, False, False]
    assert cancelled.is_set() and cleaned.is_set()
    assert thread_ids == [threading.get_ident()] * 3
    assert not handle.interrupt()
    if cleanup_fails:
        assert "fake pipeline shutdown failed" in caplog.text


def test_process_request_passes_handle_and_reports_interruption(
    fake_pipeline_clients, monkeypatch, capsys
):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "streaming")
    handle = StreamingInterruptionHandle()

    def interrupted(text, *, interruption_handle):
        assert text == "Assistant response"
        assert interruption_handle is handle
        raise asyncio.CancelledError

    monkeypatch.setattr(pipeline, "run_streaming_response", interrupted)
    assert not pipeline.process_customer_request(
        "customer request", interruption_handle=handle
    )
    assert "Voice response interrupted." in capsys.readouterr().out
    assert fake_pipeline_clients == []


def test_legacy_mode_ignores_streaming_handle(fake_pipeline_clients, monkeypatch):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "legacy")
    handle = StreamingInterruptionHandle()
    assert pipeline.process_customer_request(
        "customer request", interruption_handle=handle
    )
    assert fake_pipeline_clients[0].spoken_text == "Assistant response"
    assert not handle.interrupt()


@pytest.mark.asyncio
async def test_queued_interrupt_targets_old_task_not_new_response():
    handle = StreamingInterruptionHandle()
    task_a = asyncio.create_task(asyncio.sleep(0))
    task_b = asyncio.create_task(asyncio.sleep(0))
    try:
        with handle.track(task_a):
            assert handle.interrupt()
            assert not handle.interrupt()
        with handle.track(task_b):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task_a, timeout=1)
            await asyncio.wait_for(task_b, timeout=1)
        assert not handle.interrupt()
    finally:
        for task in (task_a, task_b):
            if not task.done():
                task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task_a, task_b, return_exceptions=True), timeout=1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("speech_fails", [False, True])
async def test_pipeline_preserves_errors_and_releases_handle(
    monkeypatch, speech_fails, caplog
):
    class FailingPlayer:
        def __init__(self, *_args):
            pass

        async def speak(self, _text):
            if speech_fails:
                raise ValueError("original playback failure")

        async def shutdown(self):
            raise OSError("pipeline cleanup failure")

    monkeypatch.setattr(pipeline, "AzureSpeechTTSProvider", lambda: object())
    monkeypatch.setattr(pipeline, "StreamingResponsePlayer", FailingPlayer)
    handle = StreamingInterruptionHandle()
    expected = ValueError if speech_fails else OSError
    with pytest.raises(expected):
        await asyncio.wait_for(
            pipeline.speak_streaming_response(
                "response", interruption_handle=handle
            ),
            timeout=1,
        )
    assert not handle.interrupt()
    assert "pipeline cleanup failure" in caplog.text


@pytest.mark.asyncio
async def test_external_interrupt_before_first_chunk_closes_provider(monkeypatch):
    started = asyncio.Event()
    closed = asyncio.Event()

    class WaitingProvider:
        async def stream(self, _text):
            started.set()
            try:
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

    monkeypatch.setattr(pipeline, "AzureSpeechTTSProvider", WaitingProvider)
    handle = StreamingInterruptionHandle()
    task = asyncio.create_task(
        pipeline.speak_streaming_response("response", interruption_handle=handle)
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert await asyncio.wait_for(
            asyncio.to_thread(handle.interrupt), timeout=1
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert closed.is_set()
        assert not handle.interrupt()
    finally:
        handle.interrupt()
        if not task.done():
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), timeout=1
        )


@pytest.mark.parametrize("incremental", ["0", "1"])
def test_incremental_flag_routes_only_streaming_mode(
    fake_pipeline_clients, monkeypatch, incremental,
):
    called = []
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "streaming")
    monkeypatch.setattr(
        pipeline, "dotenv_values",
        lambda _path: {"VOICEFORGE_LLM_TEXT_STREAMING": incremental},
    )
    monkeypatch.setattr(
        pipeline, "run_incremental_response",
        lambda text, **kwargs: called.append(("incremental", text)),
    )
    monkeypatch.setattr(
        pipeline, "run_streaming_response",
        lambda text: called.append(("complete", text)),
    )
    assert pipeline.process_customer_request("question")
    assert called == (
        [("incremental", "question")] if incremental == "1"
        else [("complete", "Assistant response")]
    )


@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
def test_incremental_error_reports_failure_without_complete_response_fallback(
    fake_pipeline_clients, monkeypatch, failure, capsys,
):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "streaming")
    paths = []

    def settings(path):
        paths.append(path)
        return {"VOICEFORGE_LLM_TEXT_STREAMING": "1"}

    monkeypatch.setattr(pipeline, "dotenv_values", settings)

    def interrupted(*_args, **_kwargs):
        raise failure

    def forbidden(*_args, **_kwargs):
        pytest.fail("Incremental mode must not issue a complete-response request")

    monkeypatch.setattr(pipeline, "run_incremental_response", interrupted)
    monkeypatch.setattr(pipeline, "OpenAI", forbidden)
    assert not pipeline.process_customer_request("question")
    assert paths == [pipeline.Path(pipeline.__file__).resolve().parents[2] / ".env"]
    assert fake_pipeline_clients == []
    assert (
        "interrupted" if failure is asyncio.CancelledError else "failed"
    ) in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1", "invalid"])
def test_legacy_ignores_enabled_incremental_flag(
    fake_pipeline_clients, monkeypatch, value,
):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "legacy")
    monkeypatch.setattr(
        pipeline, "dotenv_values", lambda _path: {"VOICEFORGE_LLM_TEXT_STREAMING": value}
    )
    assert pipeline.process_customer_request("question")
    assert fake_pipeline_clients[0].spoken_text == "Assistant response"


@pytest.mark.parametrize("value", ["yes", "", None])
def test_invalid_incremental_setting_fails_explicitly(
    fake_pipeline_clients, monkeypatch, value,
):
    monkeypatch.setenv("VOICEFORGE_TTS_OUTPUT_MODE", "streaming")
    monkeypatch.setattr(
        pipeline, "dotenv_values", lambda _path: {"VOICEFORGE_LLM_TEXT_STREAMING": value}
    )
    assert not pipeline.process_customer_request("question")


def test_incremental_sync_bridge_manages_loop_and_refuses_nested_run(monkeypatch):
    called = []

    async def speak(text, **kwargs):
        called.append(text)

    monkeypatch.setattr(pipeline, "speak_incremental_response", speak)
    pipeline.run_incremental_response("question")
    assert called == ["question"]

    async def nested():
        with pytest.raises(RuntimeError, match="active event loop"):
            pipeline.run_incremental_response("must not run")

    asyncio.run(nested())
    assert called == ["question"]
