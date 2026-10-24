import asyncio

from voiceforge.conversation import ConversationManager
from voiceforge.llm import ConversationHistorySimulatedLLMAdapter


async def main():
    manager = ConversationManager()

    manager.add_message("user", "I want to check my policy.")
    manager.add_message("assistant", "What is your policy number?")
    manager.add_message("user", "12345")

    adapter = ConversationHistorySimulatedLLMAdapter()

    async for chunk in adapter.stream_response(manager.get_history()):
        print(f"[AGENT] {chunk}")


if __name__ == "__main__":
    asyncio.run(main())