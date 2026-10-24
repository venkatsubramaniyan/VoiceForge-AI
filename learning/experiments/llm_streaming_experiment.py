import asyncio
import time

async def simulate_llm_stream():
    chunks = [
        "Hello!",
        " How can",
        " I help",
        " you today?",
    ]

    for chunk in chunks:
        await asyncio.sleep(0.5)
        yield chunk


async def process_microphone():
    for i in range(1, 6):
        await asyncio.sleep(0.3)
        print(f"\n[MIC] Processing audio frame {i}")

async def process_llm():
    start = time.perf_counter()
    previous_chunk_time = None

    async for chunk in simulate_llm_stream():
        now = time.perf_counter()

        if previous_chunk_time is None:
            ttft = now - start
            print(f"\n[METRIC] TTFT: {ttft * 1000:.0f} ms")
        else:
            inter_chunk_latency = now - previous_chunk_time
            print(
                f"\n[METRIC] Inter-chunk latency: "
                f"{inter_chunk_latency * 1000:.0f} ms"
            )

        print(f"\n[LLM] Received: {chunk}")

        previous_chunk_time = now

    total = time.perf_counter() - start
    print(f"\n[METRIC] Total generation time: {total:.2f} seconds")


async def main():
    await asyncio.gather(
        process_llm(),
        process_microphone(),
    )


if __name__ == "__main__":
    asyncio.run(main())