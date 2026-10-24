import asyncio

import pytest

from voiceforge.llm import (
    AnotherSimulatedLLMAdapter,
    LLMStreamingAdapter,
    SimulatedLLMAdapter,
)
from voiceforge.sessions import SessionManager, generate_session_response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("adapter", "expected"),
    [
        (
            SimulatedLLMAdapter(),
            ["Hello!", " How can", " I help you?"],
        ),
        (
            AnotherSimulatedLLMAdapter(),
            ["Welcome!", " This response comes", " from another adapter."],
        ),
    ],
)
async def test_simulated_adapters_follow_streaming_contract_and_chunk_order(
    adapter: LLMStreamingAdapter,
    expected: list[str],
):
    stream = adapter.stream_response([{"role": "user", "content": "Hi"}])

    assert hasattr(stream, "__aiter__")
    assert [chunk async for chunk in stream] == expected


class BlockingAdapter:
    def __init__(self):
        self.waiting_for_release = asyncio.Event()

    async def stream_response(self, messages: list[dict[str, str]]):
        yield "partial"
        self.waiting_for_release.set()
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_cancellation_stops_active_stream_without_saving_partial_response():
    manager = SessionManager()
    manager.create_session("session_A")
    manager.add_message("session_A", "user", "Help me.")
    adapter = BlockingAdapter()

    task = asyncio.create_task(
        generate_session_response(manager, "session_A", adapter)
    )
    await asyncio.wait_for(adapter.waiting_for_release.wait(), timeout=1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert manager.get_session("session_A")["messages"] == [
        {"role": "user", "content": "Help me."}
    ]
