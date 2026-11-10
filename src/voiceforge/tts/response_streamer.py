import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .contracts import AudioChunk, SegmentAudioMetadata, segment_context
from .stream_orchestrator import TTSStreamOrchestrator
from .text_segmenter import StreamingTextSegmenter, TextSegment


logger = logging.getLogger(__name__)


@dataclass
class _TextResponse:
    task: asyncio.Task[object] | None
    invalidated: bool = False


class LLMResponseAudioStreamer:
    """Streams audio for complete text responses from an LLM or agent."""

    def __init__(self, orchestrator: TTSStreamOrchestrator) -> None:
        self._orchestrator = orchestrator
        self._text_response: _TextResponse | None = None

    def stream_response(self, response_text: str) -> AsyncIterator[AudioChunk]:
        """Convert one complete response string into incremental audio chunks."""
        return self._stream_response(response_text)

    def stream_text(
        self,
        deltas: AsyncIterator[str],
        *,
        segmenter: StreamingTextSegmenter | None = None,
    ) -> AsyncIterator[AudioChunk]:
        """Own text input and synthesize its segments sequentially."""
        return self._stream_text(deltas, segmenter)

    def _invalidate_text_response(self) -> None:
        response = self._text_response
        if response is not None and not response.invalidated:
            response.invalidated = True
            if (
                response.task is not None
                and not response.task.done()
                and not response.task.cancelling()
                and response.task is not asyncio.current_task()
            ):
                response.task.cancel()

    async def cancel(self) -> None:
        """Cancel the active response's audio synthesis."""
        self._invalidate_text_response()
        await self._orchestrator.cancel()

    async def interrupt(self) -> None:
        """Interrupt active speech; equivalent to cancelling its synthesis."""
        await self.cancel()

    async def shutdown(self) -> None:
        """Stop active synthesis and release its provider stream."""
        await self.cancel()

    async def _stream_response(
        self,
        response_text: str,
    ) -> AsyncIterator[AudioChunk]:
        if not isinstance(response_text, str):
            raise TypeError("LLM response text must be a string")
        if not response_text.strip():
            return

        self._invalidate_text_response()
        provider_stream = self._orchestrator.stream(response_text)
        primary_error: BaseException | None = None
        try:
            async for chunk in provider_stream:
                yield chunk
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                await provider_stream.aclose()
            except BaseException:
                logger.warning("Response audio stream cleanup failed")
                if primary_error is None:
                    raise

    async def _stream_text(
        self,
        deltas: AsyncIterator[str],
        segmenter: StreamingTextSegmenter | None,
    ) -> AsyncIterator[AudioChunk]:
        self._invalidate_text_response()
        response = _TextResponse(asyncio.current_task())
        self._text_response = response
        segments: AsyncIterator[TextSegment] | None = None
        primary_error: BaseException | None = None
        started_at = time.monotonic()
        first_segment = True
        response_id = uuid.uuid4().hex
        segment_id = 0
        text_offset = 0
        try:
            actual_segmenter = segmenter or StreamingTextSegmenter(
                protected_phrases=getattr(self._orchestrator, "pronunciation_phrases", ()),
            )
            spans = actual_segmenter.segment_spans(deltas)
            segments = spans
            async for text in segments:
                if response.invalidated or (
                    response.task is not None and response.task.cancelling()
                ):
                    raise asyncio.CancelledError
                if first_segment:
                    first_segment = False
                    logger.info(
                        "First speakable text segment "
                        "(stage=text_first_segment elapsed_seconds=%.3f)",
                        time.monotonic() - started_at,
                    )
                segment_text = text.text
                text_offset = text.start
                tts_started = time.monotonic()
                first_pcm: float | None = None
                samples = 0
                sample_rate = 0
                token = segment_context.set((response_id, segment_id))
                try:
                    audio = (
                        self._orchestrator.stream(segment_text, normalize=False)
                        if text.hard_split else self._orchestrator.stream(segment_text)
                    )
                finally:
                    segment_context.reset(token)
                audio_error: BaseException | None = None
                try:
                    async for chunk in audio:
                        if response.invalidated or (
                            response.task is not None and response.task.cancelling()
                        ):
                            raise asyncio.CancelledError
                        if first_pcm is None:
                            first_pcm = time.monotonic()
                        metadata = SegmentAudioMetadata(
                            response_id=response_id, segment_id=segment_id,
                            text_start=text_offset, text_end=text.end,
                            tts_started_at=tts_started, first_pcm_at=first_pcm,
                            sample_offset=samples,
                        )
                        samples += len(chunk.pcm_data) // (
                            chunk.channel_count * chunk.sample_width_bytes
                        )
                        sample_rate = chunk.sample_rate_hz
                        yield chunk.model_copy(update={"segment": metadata})
                except BaseException as error:
                    audio_error = error
                    raise
                finally:
                    logger.info(
                        "Segment synthesis ended (stage=segment_end response_id=%s "
                        "segment_id=%d text_start=%d text_end=%d tts_start=%.6f "
                        "tts_end=%.6f first_pcm=%s sample_count=%d audio_seconds=%.6f "
                        "outcome=%s)",
                        response_id, segment_id, text_offset, text.end, tts_started,
                        time.monotonic(), first_pcm, samples,
                        samples / sample_rate if sample_rate else 0,
                        "error" if audio_error else "complete",
                    )
                    try:
                        await audio.aclose()
                    except BaseException:
                        logger.exception("Incremental response audio cleanup failed")
                        if audio_error is None:
                            raise
                segment_id += 1
            if response.invalidated or (
                response.task is not None and response.task.cancelling()
            ):
                raise asyncio.CancelledError
        except BaseException as error:
            primary_error = error
            raise
        finally:
            response.invalidated = True
            if self._text_response is response:
                self._text_response = None
            close = getattr(segments if segments is not None else deltas, "aclose", None)
            try:
                if close is not None:
                    await close()
            except BaseException:
                logger.exception("Incremental response text cleanup failed")
                if primary_error is None:
                    raise
