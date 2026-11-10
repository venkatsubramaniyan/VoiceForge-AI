import asyncio
from types import SimpleNamespace

import pytest

from voiceforge.tts.llm_text_source import LLMStreamError, OpenAIResponseTextSource


def event(kind, **kwargs):
    return SimpleNamespace(type=kind, **kwargs)


def completed(status="completed"):
    return event("response.completed", response=SimpleNamespace(status=status))


class FakeOpenAIStream:
    def __init__(self, events, *, after_first=None, close_error=None):
        self.events = iter(events)
        self.after_first = after_first
        self.sent_text = False
        self.waiting = asyncio.Event()
        self.closed = False
        self.close_error = close_error

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.sent_text and self.after_first is not None:
            self.waiting.set()
            await self.after_first.wait()
        try:
            value = next(self.events)
        except StopIteration:
            raise StopAsyncIteration
        if isinstance(value, BaseException):
            raise value
        if value.type == "response.output_text.delta":
            self.sent_text = True
        return value

    async def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


class FakeClient:
    def __init__(self, stream):
        self.stream = stream
        self.responses = self
        self.calls = []
        self.closed = False
        self.close_error = None

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.stream

    async def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


class CancellationResistantStream(FakeOpenAIStream):
    async def __anext__(self):
        try:
            return await super().__anext__()
        except asyncio.CancelledError:
            return event("response.output_text.delta", delta="Stale sentence. ")


def source(stream):
    client = FakeClient(stream)
    return OpenAIResponseTextSource(client, "deployment", "instructions"), client


@pytest.mark.asyncio
async def test_extracts_only_deltas_and_preserves_request_and_order(caplog):
    caplog.set_level("INFO")
    stream = FakeOpenAIStream([
        event("response.created"),
        event("response.reasoning_text.delta", delta="not spoken"),
        event("response.output_text.delta", delta="Hello"),
        event("response.output_text.delta", delta=""),
        event("response.output_text.delta", delta=". "),
        event("response.output_text.done", text="Hello. "),
        completed(),
        event("response.output_text.delta", delta="never"),
    ])
    adapter, client = source(stream)
    assert [part async for part in adapter.stream("question")] == ["Hello", ". "]
    assert client.calls == [{
        "model": "deployment", "instructions": "instructions",
        "input": "question", "stream": True,
    }]
    assert stream.closed and not client.closed
    assert "stage=llm_first_text" in caplog.text
    assert "stage=llm_complete" in caplog.text
    assert "not spoken" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [
    event("response.failed"), event("response.incomplete"), event("error"),
    completed("incomplete"),
])
async def test_failed_or_incomplete_events_propagate_and_close(terminal):
    stream = FakeOpenAIStream([
        event("response.output_text.delta", delta="Partial"), terminal,
    ])
    adapter, _ = source(stream)
    output = adapter.stream("question")
    assert await anext(output) == "Partial"
    with pytest.raises(LLMStreamError):
        await anext(output)
    assert stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [[], [completed()], [
    event("response.output_text.delta", delta=" "), completed(),
], [event("response.output_text.delta", delta="unfinished")]])
async def test_empty_or_truncated_stream_never_reports_success(events):
    stream = FakeOpenAIStream(events)
    adapter, _ = source(stream)
    with pytest.raises(LLMStreamError):
        _ = [part async for part in adapter.stream("question")]
    assert stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "cancel", "success", "early_close"])
async def test_cleanup_error_preserves_primary_error(failure, caplog):
    original = ValueError("original transport failure")
    events = [event("response.output_text.delta", delta="First. ")]
    if failure == "error":
        events.append(original)
    else:
        events.append(completed())
    stream = FakeOpenAIStream(
        events,
        after_first=asyncio.Event() if failure == "cancel" else None,
        close_error=OSError("close failed"),
    )
    adapter, _ = source(stream)
    output = adapter.stream("question")
    assert await anext(output) == "First. "
    if failure == "early_close":
        await output.aclose()
    elif failure == "cancel":
        task = asyncio.create_task(anext(output))
        try:
            await asyncio.wait_for(stream.waiting.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.wait_for(
                asyncio.gather(task, return_exceptions=True), timeout=1
            )
    else:
        with pytest.raises(ValueError if failure == "error" else OSError) as caught:
            await anext(output)
        if failure == "error":
            assert caught.value is original
    assert stream.closed
    assert "OpenAI response stream cleanup failed" in caplog.text


@pytest.mark.asyncio
async def test_cancellation_resistant_late_sdk_event_is_not_yielded():
    waiting = asyncio.Event()

    class LateStream(FakeOpenAIStream):
        async def __anext__(self):
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return event("response.output_text.delta", delta="late")

    stream = LateStream([])
    adapter, _ = source(stream)
    output = adapter.stream("question")
    task = asyncio.create_task(anext(output))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert stream.closed
    finally:
        if not task.done():
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)


@pytest.mark.asyncio
async def test_stream_open_failure_propagates():
    class Client:
        responses = None

        async def create(self, **kwargs):
            raise ValueError("open failed")

    client = Client()
    client.responses = client
    adapter = OpenAIResponseTextSource(client, "deployment", "instructions")
    with pytest.raises(ValueError, match="open failed"):
        _ = [part async for part in adapter.stream("question")]


@pytest.mark.asyncio
async def test_sdk_event_models_are_supported_without_http():
    from openai.types.responses import ResponseTextDeltaEvent
    delta = ResponseTextDeltaEvent(
        type="response.output_text.delta",
        delta="SDK text",
        content_index=0,
        output_index=0,
        item_id="test-item",
        sequence_number=1,
        logprobs=[],
    )
    stream = FakeOpenAIStream([delta, completed()])
    adapter, _ = source(stream)
    assert [part async for part in adapter.stream("question")] == ["SDK text"]
