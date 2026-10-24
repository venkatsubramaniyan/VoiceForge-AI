import asyncio


async def simulate_llm_stream():
    chunks = [
        "Your insurance policy",
        " includes health coverage,",
        " accidental benefits,",
        " and additional protection.",
    ]

    try:
        for chunk in chunks:
            await asyncio.sleep(0.5)
            print(f"[LLM] {chunk}")

    except asyncio.CancelledError:
        print("[LLM] Generation cancelled")
        raise


async def simulate_customer_interrupt(llm_task):
    await asyncio.sleep(1.2)

    print("[CUSTOMER] Interrupting the agent")
    llm_task.cancel()


async def main():
    llm_task = asyncio.create_task(simulate_llm_stream())

    interrupt_task = asyncio.create_task(
        simulate_customer_interrupt(llm_task)
    )

    await interrupt_task

    try:
        await llm_task
    except asyncio.CancelledError:
        print("[MAIN] LLM task stopped successfully")

    # Recovery: process the customer's latest request
    print("[MAIN] Starting a new response")

    async def generate_new_response():
        await asyncio.sleep(0.5)
        print(
            "[LLM] I understand. "
            "Let me help you cancel your policy."
        )

    new_llm_task = asyncio.create_task(generate_new_response())
    await new_llm_task


if __name__ == "__main__":
    asyncio.run(main())