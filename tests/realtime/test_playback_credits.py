import asyncio

import pytest

from voiceforge.realtime.app import _PlaybackCredits


def test_playback_credit_window_blocks_until_matching_acknowledgement():
    async def run():
        credits = _PlaybackCredits("turn-a")
        one_second = b"\x00\x01" * 24_000
        sent = []

        async def send(sequence):
            sent.append(sequence)

        async def send_frame(sequence):
            await credits.send_frame(
                sequence,
                one_second,
                sample_rate_hz=24_000,
                frame_width=2,
                send=lambda: send(sequence),
            )

        await send_frame(0)
        await send_frame(1)
        await send_frame(2)
        waiting = asyncio.create_task(send_frame(3))
        await asyncio.sleep(0)
        assert not waiting.done()
        assert sent == [0, 1, 2]

        assert not await credits.acknowledge("turn-b", 0)
        assert not waiting.done()
        assert await credits.acknowledge("turn-a", 0)
        await asyncio.wait_for(waiting, timeout=1)
        assert sent == [0, 1, 2, 3]
        assert not await credits.acknowledge("turn-a", 0)
        await credits.close()

        next_turn = _PlaybackCredits("turn-b")
        for sequence in range(3):
            await next_turn.send_frame(
                sequence,
                one_second,
                sample_rate_hz=24_000,
                frame_width=2,
                send=lambda: send(sequence),
            )
        next_waiting = asyncio.create_task(next_turn.send_frame(
            3,
            one_second,
            sample_rate_hz=24_000,
            frame_width=2,
            send=lambda: send(3),
        ))
        await asyncio.sleep(0)
        assert not await next_turn.acknowledge("turn-a", 0)
        assert not next_waiting.done()
        assert await next_turn.acknowledge("turn-b", 0)
        await asyncio.wait_for(next_waiting, timeout=1)
        await next_turn.close()

    asyncio.run(run())


def test_interrupted_playback_releases_waiters_and_rejects_late_acknowledgements():
    async def run():
        credits = _PlaybackCredits("turn-a")
        one_second = b"\x00\x01" * 24_000

        async def send():
            return None

        for sequence in range(3):
            await credits.send_frame(
                sequence,
                one_second,
                sample_rate_hz=24_000,
                frame_width=2,
                send=send,
            )

        waiting = asyncio.create_task(credits.send_frame(
            3,
            one_second,
            sample_rate_hz=24_000,
            frame_width=2,
            send=send,
        ))
        await asyncio.sleep(0)
        assert not waiting.done()

        await credits.close()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, timeout=1)
        assert not await credits.acknowledge("turn-a", 0)

    asyncio.run(run())


def test_failed_websocket_send_returns_its_reserved_credit():
    async def run():
        credits = _PlaybackCredits("turn-a")
        pcm = b"\x00\x01" * 24_000

        async def fail_send():
            raise RuntimeError("socket closed")

        with pytest.raises(RuntimeError, match="socket closed"):
            await credits.send_frame(
                0,
                pcm,
                sample_rate_hz=24_000,
                frame_width=2,
                send=fail_send,
            )
        assert not await credits.acknowledge("turn-a", 0)
        await credits.close()

    asyncio.run(run())
