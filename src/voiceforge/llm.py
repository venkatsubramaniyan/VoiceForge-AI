import asyncio
from typing import AsyncIterator, Protocol


class LLMStreamingAdapter(Protocol):
    def stream_response(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        ...


class SimulatedLLMAdapter:
    async def stream_response(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        chunks = [
            "Hello!",
            " How can",
            " I help you?",
        ]

        for chunk in chunks:
            await asyncio.sleep(0.5)
            yield chunk


class AnotherSimulatedLLMAdapter:
    async def stream_response(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        chunks = [
            "Welcome!",
            " This response comes",
            " from another adapter.",
        ]

        for chunk in chunks:
            await asyncio.sleep(0.3)
            yield chunk


class ConversationHistorySimulatedLLMAdapter:
    async def stream_response(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        print(f"[LLM] Received {len(messages)} messages")

        chunks = [
            "Thank you.",
            " I have received your policy number.",
        ]

        for chunk in chunks:
            await asyncio.sleep(0.5)
            yield chunk
