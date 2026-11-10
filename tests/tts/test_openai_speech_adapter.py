import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from voiceforge.tts import TTSSynthesisError
import voiceforge.tts.openai_speech_adapter as openai_adapter


class FakeResponse:
    def __init__(self, chunks=(), error=None):
        self.chunks = chunks
        self.error = error
        self.requested_chunk_sizes = []
        self.consumed_chunks = 0
        self.iteration_finalized = False

    async def iter_bytes(self, chunk_size=None):
        self.requested_chunk_sizes.append(chunk_size)
        try:
            for chunk in self.chunks:
                self.consumed_chunks += 1
                yield chunk
            if self.error is not None:
                raise self.error
        finally:
            self.iteration_finalized = True


class FakeResponseContext:
    def __init__(self, response, exit_error=None):
        self.response = response
        self.exit_error = exit_error
        self.enter_calls = 0
        self.exit_calls = 0
        self.exit_exception = None

    async def __aenter__(self):
        self.enter_calls += 1
        return self.response

    async def __aexit__(self, exc_type, exc, traceback):
        del exc_type
        del traceback
        self.exit_calls += 1
        self.exit_exception = exc
        if self.exit_error is not None:
            raise self.exit_error
        return False


class FakeClient:
    def __init__(self, response, exit_error=None):
        self.response = response
        self.context = FakeResponseContext(response, exit_error)
        self.create_kwargs = None
        self.close_calls = 0
        self.audio = SimpleNamespace(
            speech=SimpleNamespace(
                with_streaming_response=SimpleNamespace(
                    create=self.create,
                )
            )
        )

    def create(self, **kwargs):
        self.create_kwargs = kwargs
        return self.context

    async def close(self):
        self.close_calls += 1


@pytest.fixture
def config():
    return openai_adapter.OpenAISpeechTTSConfig(
        api_key="unit-test-secret",
        base_url="https://tts.example.test/v1",
        model="fixture-model",
        voice="fixture-voice",
        timeout_seconds=12.5,
    )


def provider_for(config, chunks=(), error=None, exit_error=None):
    response = FakeResponse(chunks=chunks, error=error)
    client = FakeClient(response, exit_error=exit_error)
    provider = openai_adapter.OpenAISpeechTTSProvider(config, client=client)
    return provider, client


@pytest.mark.asyncio
async def test_stream_requests_raw_pcm_and_returns_fixed_format_chunks(config):
    provider, client = provider_for(
        config,
        chunks=[b"\x00", b"\x01\x02", b"\x03\x04\x05"],
    )

    chunks = [chunk async for chunk in provider.stream("Hello")]

    assert b"".join(chunk.pcm_data for chunk in chunks) == (
        b"\x00\x01\x02\x03\x04\x05"
    )
    assert all(
        chunk.sample_rate_hz == 24_000
        and chunk.channel_count == 1
        and chunk.sample_width_bytes == 2
        for chunk in chunks
    )
    assert client.create_kwargs == {
        "input": "Hello",
        "model": "fixture-model",
        "voice": "fixture-voice",
        "response_format": "pcm",
        "timeout": 12.5,
    }
    assert client.response.requested_chunk_sizes == [4096]
    assert client.context.enter_calls == client.context.exit_calls == 1
    assert client.close_calls == 0


@pytest.mark.asyncio
async def test_reframes_large_sdk_chunks_without_yielding_oversized_pcm(config):
    data = bytes(range(256)) * 40 + b"\xFE\xFF"
    provider, client = provider_for(config, chunks=[data])

    chunks = [chunk async for chunk in provider.stream("Large response")]

    assert b"".join(chunk.pcm_data for chunk in chunks) == data
    assert max(len(chunk.pcm_data) for chunk in chunks) <= 4096
    assert all(len(chunk.pcm_data) % 2 == 0 for chunk in chunks)
    assert client.response.requested_chunk_sizes == [4096]


@pytest.mark.asyncio
async def test_slow_consumer_applies_backpressure_between_network_chunks(config):
    second_chunk_requested = asyncio.Event()

    async def network_chunks():
        yield b"\x00\x01"
        second_chunk_requested.set()
        yield b"\x02\x03"

    provider, client = provider_for(config)

    def network_iterator(chunk_size=None):
        del chunk_size
        return network_chunks()

    client.response.iter_bytes = network_iterator

    iterator = provider.stream("Slow consumer")
    first = await anext(iterator)
    assert first.pcm_data == b"\x00\x01"
    assert not second_chunk_requested.is_set()

    second = await anext(iterator)
    assert second.pcm_data == b"\x02\x03"
    assert second_chunk_requested.is_set()
    await iterator.aclose()
    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_input_is_limited_before_client_or_request_use(config):
    provider, client = provider_for(config, chunks=[b"\x00\x00"])

    with pytest.raises(ValueError, match="must not exceed 4096"):
        _ = [chunk async for chunk in provider.stream("x" * 4097)]

    assert client.create_kwargs is None
    assert client.context.enter_calls == 0


@pytest.mark.asyncio
async def test_input_at_limit_is_accepted(config):
    provider, client = provider_for(config, chunks=[b"\x00\x00"])

    chunks = [chunk async for chunk in provider.stream("x" * 4096)]

    assert chunks[0].pcm_data == b"\x00\x00"
    assert len(client.create_kwargs["input"]) == 4096


@pytest.mark.asyncio
async def test_empty_input_is_rejected_before_client_or_request_use(config):
    provider, client = provider_for(config, chunks=[b"\x00\x00"])

    with pytest.raises(ValueError, match="must not be empty"):
        _ = [chunk async for chunk in provider.stream(" \t\n")]

    assert client.create_kwargs is None


@pytest.mark.asyncio
async def test_empty_audio_is_a_synthesis_error(config):
    provider, client = provider_for(config, chunks=[b"", b""])

    with pytest.raises(TTSSynthesisError, match="returned no audio"):
        _ = [chunk async for chunk in provider.stream("No audio")]

    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_odd_trailing_byte_is_rejected(config):
    provider, client = provider_for(config, chunks=[b"\x00\x01\x02"])

    with pytest.raises(TTSSynthesisError, match="truncated PCM sample"):
        _ = [chunk async for chunk in provider.stream("Odd tail")]

    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_network_failure_is_sanitized_and_response_is_closed(config, caplog):
    provider, client = provider_for(
        config,
        chunks=[b"\x00\x00"],
        error=RuntimeError("private response with unit-test-secret"),
    )

    with pytest.raises(TTSSynthesisError, match="request failed") as raised:
        _ = [chunk async for chunk in provider.stream("Private text")]

    assert "private response" not in str(raised.value)
    assert "unit-test-secret" not in str(raised.value)
    assert "unit-test-secret" not in caplog.text
    assert client.context.exit_calls == 1
    assert isinstance(client.context.exit_exception, RuntimeError)
    assert "private response" in str(client.context.exit_exception)


@pytest.mark.asyncio
async def test_timeout_is_sanitized(config):
    provider, client = provider_for(
        config,
        error=TimeoutError("timeout including private unit-test-secret"),
    )

    with pytest.raises(TTSSynthesisError, match="request timed out") as raised:
        _ = [chunk async for chunk in provider.stream("Slow request")]

    assert "unit-test-secret" not in str(raised.value)
    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_overall_deadline_covers_request_open_and_closes_owned_client(
    config, monkeypatch
):
    open_started = asyncio.Event()
    open_cancelled = asyncio.Event()
    response = FakeResponse()
    client = FakeClient(response)

    async def blocked_enter():
        open_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            open_cancelled.set()

    client.context.__aenter__ = blocked_enter

    def make_client(**kwargs):
        del kwargs
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(
        replace(config, timeout_seconds=0.03)
    )
    pending = asyncio.create_task(anext(provider.stream("Stalled open")))

    await asyncio.wait_for(open_started.wait(), timeout=1)
    with pytest.raises(TTSSynthesisError, match="request timed out"):
        await pending

    assert open_cancelled.is_set()
    assert client.close_calls == 1
    assert client.context.exit_calls == 0


@pytest.mark.asyncio
async def test_overall_deadline_covers_blocked_read_and_closes_resources(
    config, monkeypatch
):
    read_started = asyncio.Event()
    response = FakeResponse()
    client = FakeClient(response)

    async def blocked_iter_bytes(chunk_size=None):
        response.requested_chunk_sizes.append(chunk_size)
        read_started.set()
        try:
            await asyncio.Event().wait()
            yield b"\x00\x00"
        finally:
            response.iteration_finalized = True

    response.iter_bytes = blocked_iter_bytes
    def make_client(**kwargs):
        del kwargs
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(
        replace(config, timeout_seconds=0.03)
    )
    pending = asyncio.create_task(anext(provider.stream("Stalled read")))

    await asyncio.wait_for(read_started.wait(), timeout=1)
    with pytest.raises(TTSSynthesisError, match="request timed out"):
        await pending

    assert response.iteration_finalized
    assert client.context.exit_calls == 1
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_overall_deadline_counts_consumer_pause_without_cancelling_it(config):
    provider, client = provider_for(config, chunks=[b"\x00\x01", b"\x02\x03"])
    provider.config = replace(config, timeout_seconds=0.03)
    iterator = provider.stream("Slow consumer")

    first = await anext(iterator)
    unrelated_consumer_work = asyncio.create_task(asyncio.sleep(0.05))
    await unrelated_consumer_work

    with pytest.raises(TTSSynthesisError, match="request timed out"):
        await anext(iterator)

    assert first.pcm_data == b"\x00\x01"
    assert unrelated_consumer_work.done()
    assert client.response.consumed_chunks == 1
    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_response_cleanup_error_does_not_mask_network_failure(config):
    provider, client = provider_for(
        config,
        error=RuntimeError("original network failure"),
        exit_error=RuntimeError("secondary response cleanup failure"),
    )

    with pytest.raises(TTSSynthesisError, match="request failed"):
        _ = [chunk async for chunk in provider.stream("Cleanup failure")]

    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_cancellation_closes_response_but_not_injected_client(config):
    waiting = asyncio.Event()
    response = FakeResponse()
    context = FakeResponseContext(response)
    client = FakeClient(response)
    client.context = context

    async def blocked_iter_bytes(chunk_size=None):
        response.requested_chunk_sizes.append(chunk_size)
        waiting.set()
        try:
            await asyncio.Event().wait()
            yield b"\x00\x00"
        finally:
            response.iteration_finalized = True

    response.iter_bytes = blocked_iter_bytes
    provider = openai_adapter.OpenAISpeechTTSProvider(config, client=client)
    iterator = provider.stream("Cancel")
    pending = asyncio.create_task(anext(iterator))
    await asyncio.wait_for(waiting.wait(), timeout=1)
    pending.cancel()

    with pytest.raises(asyncio.CancelledError):
        await pending

    assert response.iteration_finalized
    assert context.exit_calls == 1
    assert isinstance(context.exit_exception, asyncio.CancelledError)
    assert client.close_calls == 0


@pytest.mark.asyncio
async def test_closing_after_audio_stops_late_chunks(config):
    late_chunk_requested = asyncio.Event()

    async def network_chunks():
        yield b"\x00\x01"
        late_chunk_requested.set()
        yield b"\x02\x03"

    provider, client = provider_for(config)

    def network_iterator(chunk_size=None):
        del chunk_size
        return network_chunks()

    client.response.iter_bytes = network_iterator
    iterator = provider.stream("Close early")

    first = await anext(iterator)
    await iterator.aclose()

    assert first.pcm_data == b"\x00\x01"
    assert not late_chunk_requested.is_set()
    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_internally_created_client_is_closed_per_stream(config, monkeypatch):
    created_clients = []

    def make_client(**kwargs):
        assert kwargs == {
            "api_key": "unit-test-secret",
            "base_url": "https://tts.example.test/v1",
        }
        client = FakeClient(FakeResponse(chunks=[b"\x00\x00"]))
        created_clients.append(client)
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(config)

    for _ in range(2):
        chunks = [chunk async for chunk in provider.stream("Owned client")]
        assert chunks[0].pcm_data == b"\x00\x00"

    assert len(created_clients) == 2
    assert [client.close_calls for client in created_clients] == [1, 1]


@pytest.mark.asyncio
async def test_internally_created_client_is_closed_after_failure(config, monkeypatch):
    client = FakeClient(
        FakeResponse(error=RuntimeError("private unit-test-secret failure"))
    )
    def make_client(**kwargs):
        del kwargs
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(config)

    with pytest.raises(TTSSynthesisError, match="request failed"):
        _ = [chunk async for chunk in provider.stream("Owned failure")]

    assert client.close_calls == 1
    assert client.context.exit_calls == 1


@pytest.mark.asyncio
async def test_internally_created_client_is_closed_after_cancellation(
    config, monkeypatch
):
    started = asyncio.Event()
    response = FakeResponse()
    client = FakeClient(response)

    async def blocked_iter_bytes(chunk_size=None):
        response.requested_chunk_sizes.append(chunk_size)
        started.set()
        try:
            await asyncio.Event().wait()
            yield b"\x00\x00"
        finally:
            response.iteration_finalized = True

    response.iter_bytes = blocked_iter_bytes
    def make_client(**kwargs):
        del kwargs
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(config)
    pending = asyncio.create_task(anext(provider.stream("Owned cancellation")))
    await asyncio.wait_for(started.wait(), timeout=1)
    pending.cancel()

    with pytest.raises(asyncio.CancelledError):
        await pending

    assert response.iteration_finalized
    assert client.context.exit_calls == 1
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_client_cleanup_failure_does_not_mask_request_failure(config, monkeypatch):
    class FailingCloseClient(FakeClient):
        async def close(self):
            self.close_calls += 1
            raise RuntimeError("cleanup contains unit-test-secret")

    client = FailingCloseClient(
        FakeResponse(error=RuntimeError("original request failure"))
    )
    def make_client(**kwargs):
        del kwargs
        return client

    monkeypatch.setattr(openai_adapter, "AsyncOpenAI", make_client)
    provider = openai_adapter.OpenAISpeechTTSProvider(config)

    with pytest.raises(TTSSynthesisError, match="request failed") as raised:
        _ = [chunk async for chunk in provider.stream("Cleanup error")]

    assert "unit-test-secret" not in str(raised.value)
    assert client.close_calls == 1


def test_config_from_env_uses_root_dotenv_and_ignores_process_environment(
    monkeypatch,
):
    root = openai_adapter.Path(__file__).resolve().parents[2]
    captured = {}
    settings = {
        "VOICEFORGE_OPENAI_TTS_API_KEY": "dotenv-key",
        "VOICEFORGE_OPENAI_TTS_BASE_URL": "https://dotenv.example/v1",
        "VOICEFORGE_OPENAI_TTS_MODEL": "dotenv-model",
        "VOICEFORGE_OPENAI_TTS_VOICE": "dotenv-voice",
        "VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS": "21.5",
    }

    def fake_dotenv_values(path, interpolate):
        captured["path"] = path
        captured["interpolate"] = interpolate
        return settings

    monkeypatch.setattr(openai_adapter, "dotenv_values", fake_dotenv_values)
    monkeypatch.setenv("VOICEFORGE_OPENAI_TTS_API_KEY", "environment-key")

    config = openai_adapter.OpenAISpeechTTSConfig.from_env()

    assert captured == {
        "path": root / ".env",
        "interpolate": False,
    }
    assert config.api_key == "dotenv-key"
    assert config.base_url == "https://dotenv.example/v1"
    assert config.model == "dotenv-model"
    assert config.voice == "dotenv-voice"
    assert config.timeout_seconds == 21.5
    assert "dotenv-key" not in repr(config)


def test_config_defaults_and_validation():
    config = openai_adapter.OpenAISpeechTTSConfig(api_key="unit-test-secret")
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model == "gpt-4o-mini-tts"
    assert config.voice == "alloy"
    assert config.timeout_seconds == 60.0

    with pytest.raises(ValueError, match="API_KEY"):
        openai_adapter.OpenAISpeechTTSConfig(api_key="")
    with pytest.raises(ValueError, match="must be positive"):
        openai_adapter.OpenAISpeechTTSConfig(
            api_key="unit-test-secret",
            timeout_seconds=0,
        )


def test_bad_timeout_in_dotenv_is_reported_without_echoing_value(monkeypatch):
    def fake_dotenv_values(path, interpolate):
        del path, interpolate
        return {
            "VOICEFORGE_OPENAI_TTS_API_KEY": "dotenv-key",
            "VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS": "private-invalid-value",
        }

    monkeypatch.setattr(
        openai_adapter,
        "dotenv_values",
        fake_dotenv_values,
    )

    with pytest.raises(
        ValueError, match="VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS must be a number"
    ) as raised:
        openai_adapter.OpenAISpeechTTSConfig.from_env()

    assert "private-invalid-value" not in str(raised.value)
