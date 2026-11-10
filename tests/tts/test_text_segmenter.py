import asyncio
from collections.abc import AsyncIterator

import pytest

import voiceforge.tts.text_segmenter as segmenter_module
from voiceforge.tts.text_segmenter import StreamingTextSegmenter


async def deltas(*parts: str) -> AsyncIterator[str]:
    for part in parts:
        yield part


def segmenter(target: int = 160, maximum: int = 512) -> StreamingTextSegmenter:
    return StreamingTextSegmenter(target, maximum)


async def collect(*parts: str) -> list[str]:
    return [part async for part in segmenter().segment(deltas(*parts))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello. Next sentence! Final tail", ["Hello.", "Next sentence!", "Final tail"]),
        ("Yes. No? Okay!", ["Yes.", "No?", "Okay!"]),
        ('He said "Hello!" Then left.', ['He said "Hello!"', "Then left."]),
        ("What?! (Really?) Yes.", ["What?!", "(Really?)", "Yes."]),
        ("Dr. Smith met Mr. Jones. All good.", ["Dr. Smith met Mr. Jones.", "All good."]),
        ("A. Smith paid 3.14 dollars. Done.", ["A. Smith paid 3.14 dollars.", "Done."]),
        ("Use e.g. a blue pen. Next.", ["Use e.g. a blue pen.", "Next."]),
        ("The U.S. office opens at 9 a.m. today. Next.",
         ["The U.S. office opens at 9 a.m. today.", "Next."]),
        ("Wait... still thinking. Done.", ["Wait... still thinking.", "Done."]),
        ("One\nunfinished phrase", ["One\nunfinished phrase"]),
        ("", []),
        (" \n\t ", []),
    ],
)
async def test_segmentation_is_independent_of_delta_boundaries(text, expected):
    assert await collect(text) == expected
    assert await collect(*text) == expected
    for split in range(len(text) + 1):
        assert await collect(text[:split], "", text[split:]) == expected


@pytest.mark.asyncio
async def test_first_sentence_emitted_before_input_finishes():
    release = asyncio.Event()
    completed = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            yield "Hel"
            yield "lo."
            yield " "
            await release.wait()
            yield "Final tail"
            completed.set()
        finally:
            closed.set()

    stream = segmenter().segment(source())
    try:
        assert await asyncio.wait_for(anext(stream), timeout=1) == "Hello."
        assert not completed.is_set()
        assert not closed.is_set()
        release.set()
        assert await asyncio.wait_for(anext(stream), timeout=1) == "Final tail"
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
        assert completed.is_set() and closed.is_set()
    finally:
        release.set()
        await asyncio.wait_for(stream.aclose(), timeout=1)


@pytest.mark.asyncio
async def test_sentence_lookahead_keeps_closing_quotes_and_initials():
    assert await collect('Say "Hi.', '"', " Next.") == ['Say "Hi."', "Next."]
    assert await collect("Ask D", "r.", " ", "A.", " Smith. ", "Okay.") == [
        "Ask Dr. A. Smith.", "Okay.",
    ]


@pytest.mark.asyncio
async def test_normal_tail_flushed_once_and_empty_deltas_ignored():
    assert await collect("", "  incomplete", "", " tail  ", "") == ["incomplete tail"]
    assert await collect("Done.", "") == ["Done."]


@pytest.mark.asyncio
async def test_target_splits_at_whitespace_without_losing_words():
    stream = segmenter(12, 24).segment(deltas("alpha beta gamma delta epsilon"))
    assert [part async for part in stream] == [
        "alpha beta", "gamma delta", "epsilon",
    ]


@pytest.mark.asyncio
async def test_length_based_splitting_does_not_depend_on_delta_sizes():
    text = "alpha beta. averylongword followed by words! tail"
    expected = [
        part async for part in segmenter(8, 16).segment(deltas(*text))
    ]
    for split in range(len(text) + 1):
        actual = [
            part async for part in segmenter(8, 16).segment(
                deltas(text[:split], text[split:])
            )
        ]
        assert actual == expected


@pytest.mark.asyncio
async def test_oversized_delta_never_exceeds_buffer_limit():
    sizes = []

    class ObservedSegmenter(StreamingTextSegmenter):
        def _cut(self, text: str) -> int:
            sizes.append(len(text))
            return super()._cut(text)

    text = "a" * 10_003
    pieces = [
        part async for part in ObservedSegmenter(12, 24).segment(deltas(text))
    ]
    assert "".join(pieces) == text
    assert max(map(len, pieces)) <= 24
    assert max(sizes) == 24
    assert pieces[-1] == "a" * (len(text) % 24)


@pytest.mark.asyncio
async def test_large_whitespace_input_is_discarded_without_empty_segments():
    assert [
        part async for part in segmenter(8, 16).segment(
            deltas(" " * 1000, "Hi. ", "\t" * 1000)
        )
    ] == ["Hi."]


@pytest.mark.asyncio
async def test_cancellation_discards_tail_and_closes_upstream():
    waiting = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            yield "unfinished"
            waiting.set()
            await asyncio.Event().wait()
            yield "should never be emitted"
        finally:
            closed.set()

    stream = segmenter().segment(source())
    task = asyncio.create_task(anext(stream))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert closed.is_set()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)
        await asyncio.wait_for(stream.aclose(), timeout=1)


@pytest.mark.asyncio
async def test_cancellation_survives_input_close_failure(caplog):
    waiting = asyncio.Event()

    class Source:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            waiting.set()
            await asyncio.Event().wait()
            return "unreachable"

        async def aclose(self) -> None:
            self.closed = True
            raise OSError("close failed during cancellation")

    source = Source()
    stream = segmenter().segment(source)
    task = asyncio.create_task(anext(stream))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert source.closed
        assert "close failed during cancellation" in caplog.text
    finally:
        if not task.done():
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)
        await asyncio.wait_for(stream.aclose(), timeout=1)


@pytest.mark.asyncio
async def test_early_close_discards_buffer_and_closes_source_idempotently():
    closed = asyncio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            yield "First. unfinished tail"
            pytest.fail("Early close must not read another delta")
        finally:
            closed.set()

    stream = segmenter().segment(source())
    assert await asyncio.wait_for(anext(stream), timeout=1) == "First."
    await asyncio.wait_for(stream.aclose(), timeout=1)
    await asyncio.wait_for(stream.aclose(), timeout=1)
    assert closed.is_set()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=1)


@pytest.mark.asyncio
async def test_consumer_controls_upstream_reads_without_prefetch():
    reads = []
    closed = asyncio.Event()

    async def source() -> AsyncIterator[str]:
        try:
            reads.append(1)
            yield "First. "
            reads.append(2)
            yield "Second. "
        finally:
            closed.set()

    stream = segmenter().segment(source())
    try:
        assert reads == []
        assert await asyncio.wait_for(anext(stream), timeout=1) == "First."
        assert reads == [1]
    finally:
        await asyncio.wait_for(stream.aclose(), timeout=1)
    assert closed.is_set()
    assert reads == [1]


@pytest.mark.asyncio
async def test_minimum_buffer_size_makes_progress_without_text_loss():
    text = "ab cd!"
    pieces = [
        part async for part in segmenter(1, 1).segment(deltas(text))
    ]
    assert pieces == ["a", "b", "c", "d", "!"]


@pytest.mark.asyncio
async def test_source_error_does_not_flush_partial_tail():
    error = RuntimeError("original input failure")

    async def source() -> AsyncIterator[str]:
        yield "First. unfinished"
        raise error

    stream = segmenter().segment(source())
    assert await anext(stream) == "First."
    with pytest.raises(RuntimeError) as caught:
        await anext(stream)
    assert caught.value is error
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("source_fails", [False, True])
async def test_cleanup_error_visible_without_masking_original(source_fails, caplog):
    original = RuntimeError("original input failure")
    cleanup = OSError("input close failure")

    class Source:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if source_fails:
                raise original
            raise StopAsyncIteration

        async def aclose(self):
            raise cleanup

    expected = original if source_fails else cleanup
    with pytest.raises(type(expected)) as caught:
        _ = [part async for part in segmenter().segment(Source())]
    assert caught.value is expected
    assert "Text input cleanup failed" in caplog.text


@pytest.mark.asyncio
async def test_non_string_delta_is_rejected_and_source_closed():
    class Source:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            return None

        async def aclose(self):
            self.closed = True

    source = Source()
    with pytest.raises(TypeError, match="must be strings"):
        _ = [part async for part in segmenter().segment(source)]
    assert source.closed


@pytest.mark.asyncio
async def test_same_segmenter_has_independent_concurrent_iterators():
    shared = segmenter()
    first, second = await asyncio.wait_for(
        asyncio.gather(
            _collect(shared.segment(deltas("A. ", "Alpha tail"))),
            _collect(shared.segment(deltas("B! ", "Beta tail"))),
        ),
        timeout=1,
    )
    assert first == ["A. Alpha tail"]
    assert second == ["B!", "Beta tail"]


async def _collect(stream: AsyncIterator[str]) -> list[str]:
    return [part async for part in stream]


def test_settings_are_loaded_from_project_root_dotenv(monkeypatch):
    paths = []

    def settings(path):
        paths.append(path)
        return {
            "VOICEFORGE_TTS_TEXT_SEGMENT_TARGET_CHARS": "40",
            "VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS": "90",
        }

    monkeypatch.setattr(segmenter_module, "dotenv_values", settings)
    configured = StreamingTextSegmenter()
    assert (configured.target_chars, configured.max_buffer_chars) == (40, 90)
    assert paths == [segmenter_module.Path(__file__).resolve().parents[2] / ".env"]
    assert segmenter(10, 20).target_chars == 10
    assert len(paths) == 1


def test_missing_settings_use_defaults_and_overrides_are_independent(monkeypatch):
    monkeypatch.setattr(segmenter_module, "dotenv_values", lambda _path: {})
    configured = StreamingTextSegmenter()
    assert (configured.target_chars, configured.max_buffer_chars) == (160, 512)
    assert StreamingTextSegmenter(target_chars=20).target_chars == 20
    assert StreamingTextSegmenter(max_buffer_chars=200).max_buffer_chars == 200


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "invalid", "2.5", float("inf")])
@pytest.mark.parametrize("setting", ["target_chars", "max_buffer_chars"])
def test_invalid_explicit_limits_are_rejected(value, setting):
    kwargs = {"target_chars": 10, "max_buffer_chars": 20, setting: value}
    with pytest.raises(ValueError, match="positive integer"):
        StreamingTextSegmenter(**kwargs)


def test_target_must_fit_buffer():
    with pytest.raises(ValueError, match="must not exceed"):
        segmenter(21, 20)


def test_invalid_dotenv_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(
        segmenter_module, "dotenv_values",
        lambda _path: {"VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS": "nan"},
    )
    with pytest.raises(ValueError, match="VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS"):
        StreamingTextSegmenter()
