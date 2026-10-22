import asyncio


async def receive_audio():
    print("Receiving audio started")
    await asyncio.sleep(2)
    print("Receiving audio completed")


async def send_audio():
    print("Sending audio started")
    await asyncio.sleep(1)
    print("Sending audio completed")


#async def main():
#     await asyncio.gather(
#         receive_audio(),
#         send_audio()
#     )

# async def main():
#     await receive_audio()
#     await send_audio()

async def main():
    receive_task = asyncio.create_task(receive_audio())
    send_task = asyncio.create_task(send_audio())

    print("Both tasks scheduled")

    print("I can do something else")

    await receive_task
    await send_task



asyncio.run(main())
