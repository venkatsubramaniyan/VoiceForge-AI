import asyncio
import wave
import time
import math

async def producer(queue):
    with wave.open("test.wav", "rb") as audio:

        i = 0
        while True:
            chunk = audio.readframes(1600)
            if not chunk:
                break

            i += 1

            await queue.put((chunk, time.perf_counter()))

            print(f"Produced chunk {i} | Bytes: {len(chunk)} | Queue size: {queue.qsize()}")

            await asyncio.sleep(0.1)
        await queue.put(None)

async def consumer(queue):
    processing_times = []
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break
        chunk, queued_at = item

        waiting_time_ms = (time.perf_counter() - queued_at) * 1000

        print(f"Queue waiting time: {waiting_time_ms:.2f} ms")


        if chunk is None:
            queue.task_done()
            break

        print(f"Consumed: {len(chunk)} bytes | Queue size: {queue.qsize()}")

        start = time.perf_counter()

        await asyncio.sleep(0.3)

        processing_time = time.perf_counter() - start
        processing_times.append(processing_time)
        print(f"Chunk processing time: {processing_time:.3f} seconds")

        queue.task_done()
    average = sum(processing_times) / len(processing_times)
    print(f"Average chunk processing time: {average * 1000:.2f} ms")
    slowest = max(processing_times)
    print(f"Slowest chunk processing time: {slowest * 1000:.2f} ms")
    sorted_times = sorted(processing_times)
    p95_index = math.ceil(0.95 * len(sorted_times)) - 1
    p95 = sorted_times[p95_index]

    print(f"P95 chunk processing time: {p95 * 1000:.2f} ms")

    p99_index = math.ceil(0.99 * len(sorted_times)) - 1
    p99 = sorted_times[p99_index]
    print(f"P99 chunk processing time: {p99 * 1000:.2f} ms")


async def main():
    queue = asyncio.Queue(maxsize=2)

    start_time = time.perf_counter()

    producer_task = asyncio.create_task(producer(queue))
    consumer_task = asyncio.create_task(consumer(queue))

    await producer_task
    await queue.join()

    elapsed = time.perf_counter() - start_time

    print("All audio chunks processed")
    print(f"Total processing time: {elapsed:.2f} seconds")

    await consumer_task



asyncio.run(main())
