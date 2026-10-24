import asyncio
from voiceforge.llm import (
    AnotherSimulatedLLMAdapter,
    LLMStreamingAdapter,
    SimulatedLLMAdapter,
)

async def main():
    adapter: LLMStreamingAdapter = AnotherSimulatedLLMAdapter()

    messages = [
        {"role": "user", "content": "Hello"}
    ]

    async for chunk in adapter.stream_response(messages):
        print(f"[LLM] {chunk}")


if __name__ == "__main__":
    asyncio.run(main())