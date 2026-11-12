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


def test_turn_completion_waits_for_all_playback_acknowledgements():
    async def run():
        credits = _PlaybackCredits("turn-a")
        frame = b"\x00\x01" * 240

        async def send():
            pass

        for sequence in range(2):
            await credits.send_frame(
                sequence,
                frame,
                sample_rate_hz=24_000,
                frame_width=2,
                send=send,
            )

        drained = asyncio.create_task(credits.wait_until_drained(timeout=1))
        await asyncio.sleep(0)
        assert await credits.acknowledge("turn-a", 0)
        await asyncio.sleep(0)
        assert not drained.done()
        assert await credits.acknowledge("turn-a", 1)
        assert await drained
        await credits.close()

    asyncio.run(run())


def test_playback_acknowledgement_drain_has_a_bounded_timeout():
    async def run():
        credits = _PlaybackCredits("turn-a")
        frame = b"\x00\x01" * 240

        async def send():
            pass

        await credits.send_frame(
            0,
            frame,
            sample_rate_hz=24_000,
            frame_width=2,
            send=send,
        )
        assert not await credits.wait_until_drained(timeout=0.001)
        await credits.close()

    asyncio.run(run())


def test_delivered_text_requires_every_frame_of_a_completed_segment():
    async def run():
        credits = _PlaybackCredits("turn-a")
        frame = b"\x00\x01" * 240

        async def send():
            pass

        credits.register_segment(0, "First segment. ")
        credits.register_segment(1, "Second segment.")
        for sequence, segment_id in ((0, 0), (1, 0), (2, 1)):
            await credits.send_frame(
                sequence,
                frame,
                sample_rate_hz=24_000,
                frame_width=2,
                segment_id=segment_id,
                send=send,
            )
        credits.complete_segment(0)
        credits.complete_segment(1)

        assert await credits.acknowledge("turn-a", 0)
        assert credits.delivered_text() == ""
        assert await credits.acknowledge("turn-a", 1)
        assert credits.delivered_text() == "First segment. "
        assert await credits.acknowledge("turn-a", 2)
        assert credits.delivered_text() == "First segment. Second segment."
        await credits.close()

    asyncio.run(run())
