import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Coroutine
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from .contracts import AudioChunk, TTSProvider
from .settings import positive_integer
from .text_preprocessor import TextPreprocessor


logger = logging.getLogger(__name__)
DEFAULT_CANCELLATION_TIMEOUT_SECONDS = 5.0
_CANCELLATION_TIMEOUT_SETTING = (
    "VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS"
)


@dataclass(frozen=True)
class _EndOfStream:
    pass


_END_OF_STREAM = _EndOfStream()


@dataclass
class _SpeechRequest:
    queue: asyncio.Queue[AudioChunk | Exception | _EndOfStream] = field(
        default_factory=asyncio.Queue
    )
    producer: asyncio.Task[None] | None = None
    shutdown: asyncio.Task[None] | None = None
    invalidated: bool = False


def _cancellation_timeout_from_env() -> float:
    project_root = Path(__file__).resolve().parents[3]
    configured = dotenv_values(project_root / ".env").get(
        _CANCELLATION_TIMEOUT_SETTING
    )
    if configured is None or not configured.strip():
        return DEFAULT_CANCELLATION_TIMEOUT_SECONDS
    try:
        timeout = float(configured)
    except ValueError:
        raise ValueError(
            f"{_CANCELLATION_TIMEOUT_SETTING} must be a positive number"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"{_CANCELLATION_TIMEOUT_SETTING} must be a positive number"
        )
    return timeout


class TTSStreamOrchestrator:
    """Coordinates provider streams with latest-request-wins semantics."""

    def __init__(
        self,
        provider: TTSProvider,
        cancellation_timeout_seconds: float | None = None,
        *,
        preprocessor: TextPreprocessor | None = None,
        queue_chunks: int | None = None,
    ) -> None:
        timeout = (
            _cancellation_timeout_from_env()
            if cancellation_timeout_seconds is None
            else cancellation_timeout_seconds
        )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("cancellation timeout must be a positive number")

        self._provider = provider
        self._preprocessor = preprocessor or TextPreprocessor.from_env()
        self._queue_chunks = queue_chunks if queue_chunks is not None else positive_integer(
            "VOICEFORGE_TTS_AUDIO_QUEUE_CHUNKS", 8,
        )
        if (
            isinstance(self._queue_chunks, bool) or not isinstance(self._queue_chunks, int)
            or self._queue_chunks <= 0
        ):
            raise ValueError("queue_chunks must be a positive integer")
        self._cancellation_timeout_seconds = float(timeout)
        self._state_lock = asyncio.Lock()
        self._active_request: _SpeechRequest | None = None
        self._owned_tasks: set[asyncio.Task[None]] = set()

    def stream(self, text: str, *, normalize: bool = True) -> AsyncIterator[AudioChunk]:
        return self._stream(text, normalize, copy_context())

    @property
    def pronunciation_phrases(self) -> tuple[str, ...]:
        return tuple(self._preprocessor.pronunciations) if self._preprocessor.active else ()

    async def cancel(self) -> None:
        """Invalidate active speech and wait at most the configured timeout."""
        async with self._state_lock:
            request = self._active_request
            if request is None:
                return
            self._active_request = None
            shutdown = self._begin_shutdown(request)

        if shutdown is not None:
            await asyncio.shield(shutdown)

    async def _stream(
        self, text: str, normalize: bool, context: Context,
    ) -> AsyncIterator[AudioChunk]:
        request = _SpeechRequest(queue=asyncio.Queue(maxsize=self._queue_chunks))
        async with self._state_lock:
            previous = self._active_request
            self._active_request = request
            if previous is not None:
                self._begin_shutdown(previous)
            request.producer = self._create_owned_task(
                self._produce(request, text, normalize), context=context,
            )

        try:
            while True:
                item = await request.queue.get()
                if isinstance(item, _EndOfStream):
                    return

                async with self._state_lock:
                    is_active = (
                        self._active_request is request
                        and not request.invalidated
                    )
                if not is_active:
                    return

                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            async with self._state_lock:
                if self._active_request is request:
                    self._active_request = None
                shutdown = self._begin_shutdown(request)
            if shutdown is not None:
                await asyncio.shield(shutdown)

    async def _produce(self, request: _SpeechRequest, text: str, normalize: bool) -> None:
        provider_stream: AsyncIterator[AudioChunk] | None = None
        primary_error: Exception | None = None
        producer_started_at = time.monotonic()
        first_chunk_received = False
        try:
            logger.info("TTS provider stream opened (stage=provider_start)")
            prepare = getattr(self._provider, "stream_prepared", None)
            if prepare is not None and normalize:
                provider_stream = prepare(text, self._preprocessor)
            else:
                provider_stream = self._provider.stream(
                    self._preprocessor.normalize(text) if normalize else text
                )
            async for chunk in provider_stream:
                if request.invalidated:
                    break
                if not first_chunk_received:
                    first_chunk_received = True
                    logger.info(
                        "First TTS chunk received "
                        "(stage=provider_first_chunk elapsed_seconds=%.3f)",
                        time.monotonic() - producer_started_at,
                    )
                frame_width = chunk.channel_count * chunk.sample_width_bytes
                limit = max(frame_width, 16_384 // frame_width * frame_width)
                for offset in range(0, len(chunk.pcm_data), limit):
                    if request.invalidated:
                        break
                    await request.queue.put(chunk.model_copy(update={
                        "pcm_data": chunk.pcm_data[offset:offset + limit],
                    }))
        except asyncio.CancelledError:
            pass
        except Exception as error:
            primary_error = error
            if not request.invalidated:
                await request.queue.put(error)
        finally:
            cleanup_started_at = time.monotonic()
            close = (
                getattr(provider_stream, "aclose", None)
                if provider_stream is not None
                else None
            )
            if close is not None:
                try:
                    await close()
                except asyncio.CancelledError:
                    pass
                except Exception as error:
                    if primary_error is None:
                        logger.warning("TTS provider stream cleanup failed")
                    else:
                        logger.warning(
                            "TTS provider cleanup failed after stream error"
                        )
                    if primary_error is None and not request.invalidated:
                        await request.queue.put(error)
            if not request.invalidated:
                await request.queue.put(_END_OF_STREAM)
            logger.info(
                "TTS provider stream ended "
                "(stage=provider_end elapsed_seconds=%.3f "
                "cleanup_elapsed_seconds=%.3f)",
                time.monotonic() - producer_started_at,
                time.monotonic() - cleanup_started_at,
            )

    def _begin_shutdown(
        self,
        request: _SpeechRequest,
    ) -> asyncio.Task[None] | None:
        request.invalidated = True
        while not request.queue.empty():
            request.queue.get_nowait()
        request.queue.put_nowait(_END_OF_STREAM)
        if request.shutdown is not None:
            return request.shutdown
        if request.producer is None or request.producer.done():
            return None

        request.producer.cancel()
        request.shutdown = self._create_owned_task(
            self._wait_for_shutdown(request.producer)
        )
        return request.shutdown

    async def _wait_for_shutdown(
        self,
        producer: asyncio.Task[None],
    ) -> None:
        done, _ = await asyncio.wait(
            {producer},
            timeout=self._cancellation_timeout_seconds,
        )
        if not done:
            logger.warning(
                "TTS provider cleanup exceeded cancellation timeout; "
                "the provider may still be stopping "
                "(stage=orchestrator_cancel elapsed_seconds=%.3f "
                "timeout_seconds=%.3f)",
                self._cancellation_timeout_seconds,
                self._cancellation_timeout_seconds,
            )

    def _create_owned_task(
        self,
        coroutine: Coroutine[Any, Any, None],
        *,
        context: Context | None = None,
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine, context=context)
        self._owned_tasks.add(task)
        task.add_done_callback(self._on_owned_task_done)
        return task

    def _on_owned_task_done(self, task: asyncio.Task[None]) -> None:
        self._owned_tasks.discard(task)
        if not task.cancelled():
            task.exception()
