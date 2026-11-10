import asyncio
import logging
import math
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sounddevice as sd
from dotenv import dotenv_values

from .contracts import AudioChunk, SegmentAudioMetadata
from .settings import positive_integer
from .response_streamer import LLMResponseAudioStreamer
from .text_segmenter import StreamingTextSegmenter


logger = logging.getLogger(__name__)
_PLAYBACK_STALL_TIMEOUT_SECONDS = 10.0
_PLAYBACK_DRAIN_MARGIN_SECONDS = 2.0
_PLAYBACK_TIMEOUT_POLL_SECONDS = 0.1
_PLAYBACK_STALL_TIMEOUT_SETTING = (
    "VOICEFORGE_TTS_PLAYBACK_STALL_TIMEOUT_SECONDS"
)
_PLAYBACK_DRAIN_MARGIN_SETTING = (
    "VOICEFORGE_TTS_PLAYBACK_DRAIN_MARGIN_SECONDS"
)
_PCM_FORMATS = {2: "int16"}


def _validate_positive_setting(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive number")


def _playback_settings_from_env() -> tuple[float, float]:
    project_root = Path(__file__).resolve().parents[3]
    values = dotenv_values(project_root / ".env")

    def read_setting(name: str, default: float) -> float:
        configured = values.get(name)
        if configured is None or not configured.strip():
            return default
        try:
            value = float(configured)
        except ValueError:
            raise ValueError(f"{name} must be a positive number") from None
        _validate_positive_setting(name, value)
        return value

    return (
        read_setting(
            _PLAYBACK_STALL_TIMEOUT_SETTING,
            _PLAYBACK_STALL_TIMEOUT_SECONDS,
        ),
        read_setting(
            _PLAYBACK_DRAIN_MARGIN_SETTING,
            _PLAYBACK_DRAIN_MARGIN_SECONDS,
        ),
    )


def _output_latency_seconds(output_stream: Any) -> float:
    try:
        latency = output_stream.latency
        if isinstance(latency, tuple):
            latency = latency[-1]
        latency_seconds = float(latency)
    except (
        AttributeError,
        TypeError,
        ValueError,
        IndexError,
        sd.PortAudioError,
    ):
        logger.warning(
            "PCM output latency unavailable; using callback-buffer estimate"
        )
        return 0.0
    if not math.isfinite(latency_seconds) or latency_seconds <= 0:
        return 0.0
    return latency_seconds


@dataclass
class _PlaybackSession:
    loop: asyncio.AbstractEventLoop
    task: asyncio.Task[Any] | None = None
    started_at: float = field(default_factory=time.monotonic)
    device_lock: threading.Lock = field(default_factory=threading.Lock)
    lock: threading.Lock = field(default_factory=threading.Lock)
    buffer: bytearray = field(default_factory=bytearray)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    output_stream: Any = None
    metadata: tuple[int, int, int] | None = None
    callback_error: BaseException | None = None
    input_finished: threading.Event = field(default_factory=threading.Event)
    callback_observed_eos: threading.Event = field(default_factory=threading.Event)
    callback_stop_raised: threading.Event = field(default_factory=threading.Event)
    finished_callback_invoked: threading.Event = field(default_factory=threading.Event)
    natural_finished_callback: threading.Event = field(default_factory=threading.Event)
    total_enqueued_bytes: int = 0
    total_consumed_bytes: int = 0
    callback_invocations: int = 0
    last_callback_frames: int = 0
    last_output_buffer_bytes: int = 0
    callback_exception_count: int = 0
    callback_error_type: str | None = None
    cancelled: bool = False
    device_failed: bool = False
    pending_segments: deque[tuple[int, SegmentAudioMetadata]] = field(default_factory=deque)


class PCMPlayback:
    """Plays validated PCM chunks through a callback-driven RawOutputStream."""

    def __init__(
        self,
        output_stream_factory: Any = sd.RawOutputStream,
        finish_timeout_seconds: float | None = None,
        *,
        stall_timeout_seconds: float | None = None,
        drain_margin_seconds: float | None = None,
        max_buffer_bytes: int | None = None,
    ) -> None:
        if finish_timeout_seconds is not None and stall_timeout_seconds is not None:
            raise ValueError(
                "Specify either finish_timeout_seconds or "
                "stall_timeout_seconds, not both"
            )
        configured_stall, configured_margin = _playback_settings_from_env()
        stall_timeout = (
            stall_timeout_seconds
            if stall_timeout_seconds is not None
            else finish_timeout_seconds
            if finish_timeout_seconds is not None
            else configured_stall
        )
        drain_margin = (
            configured_margin
            if drain_margin_seconds is None
            else drain_margin_seconds
        )
        _validate_positive_setting(
            _PLAYBACK_STALL_TIMEOUT_SETTING, stall_timeout
        )
        _validate_positive_setting(
            _PLAYBACK_DRAIN_MARGIN_SETTING, drain_margin
        )
        self._output_stream_factory = output_stream_factory
        self._stall_timeout_seconds = float(stall_timeout)
        self._drain_margin_seconds = float(drain_margin)
        self._max_buffer_bytes = (
            positive_integer("VOICEFORGE_TTS_PLAYBACK_BUFFER_BYTES", 192_000)
            if max_buffer_bytes is None else max_buffer_bytes
        )
        if (
            isinstance(self._max_buffer_bytes, bool) or not isinstance(self._max_buffer_bytes, int)
            or self._max_buffer_bytes <= 0
        ):
            raise ValueError("max_buffer_bytes must be a positive integer")
        self._state_lock = asyncio.Lock()
        self._active_session: _PlaybackSession | None = None

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> None:
        session = _PlaybackSession(
            asyncio.get_running_loop(),
            task=asyncio.current_task(),
        )
        logger.info("PCM playback started (stage=playback_start)")
        async with self._state_lock:
            previous = self._active_session
            self._active_session = session

        if previous is not None:
            self._abort_session(previous)
            if previous.task is not None and previous.task is not session.task:
                previous.task.cancel()

        device_watch = asyncio.create_task(self._watch_device(session))
        try:
            async for chunk in chunks:
                await self._write_chunk(session, chunk)

            with session.lock:
                session.input_finished.set()
                output_stream = session.output_stream
            logger.info(
                "PCM producer reached end of stream (stage=playback_end_of_stream "
                "elapsed_seconds=%.3f)",
                time.monotonic() - session.started_at,
            )
            if output_stream is not None:
                drain_started_at = time.monotonic()
                try:
                    await self._wait_for_drain(session, output_stream)
                except TimeoutError:
                    self._log_diagnostics(
                        session,
                        "timeout",
                        time.monotonic() - drain_started_at,
                    )
                    logger.exception(
                        "PCM device did not signal playback completion "
                        "(stage=playback_drain elapsed_seconds=%.3f)",
                        time.monotonic() - drain_started_at,
                    )
                    raise
                self._log_diagnostics(
                    session,
                    "completion",
                    time.monotonic() - drain_started_at,
                )
                if session.callback_error is not None:
                    raise RuntimeError(
                        "PCM playback device callback failed"
                    ) from session.callback_error
                logger.info(
                    "PCM playback drained "
                    "(stage=playback_drain elapsed_seconds=%.3f)",
                    time.monotonic() - drain_started_at,
                )
        except BaseException as error:
            try:
                await self._release_session(session, abort=True)
            except Exception:
                logger.warning("PCM playback cleanup failed")
            if isinstance(error, asyncio.CancelledError) and session.device_failed:
                raise RuntimeError("PCM playback device callback failed") from session.callback_error
            raise
        else:
            await self._release_session(session, abort=False)
            logger.info(
                "PCM playback finished "
                "(stage=playback_complete elapsed_seconds=%.3f)",
                time.monotonic() - session.started_at,
            )
        finally:
            device_watch.cancel()
            await asyncio.gather(device_watch, return_exceptions=True)

    @staticmethod
    async def _watch_device(session: _PlaybackSession) -> None:
        # A device failure must also stop a pending upstream LLM/text read.
        await session.finished.wait()
        with session.lock:
            unexpected = not session.input_finished.is_set() and not session.cancelled
            if unexpected:
                session.device_failed = True
        if unexpected and session.task is not None and not session.task.cancelling():
            session.task.cancel()

    async def cancel(self) -> None:
        """Abort playback and discard buffered PCM for the active response."""
        async with self._state_lock:
            session = self._active_session
            self._active_session = None
        if session is not None:
            self._abort_session(session)
            task = session.task
            if task is not None and task is not asyncio.current_task():
                task.cancel()

    async def close(self) -> None:
        await self.cancel()

    async def _write_chunk(
        self,
        session: _PlaybackSession,
        chunk: AudioChunk,
    ) -> None:
        metadata = (
            chunk.sample_rate_hz,
            chunk.channel_count,
            chunk.sample_width_bytes,
        )
        if chunk.sample_width_bytes not in _PCM_FORMATS:
            raise ValueError(
                "PCM playback supports only 16-bit signed audio"
            )

        start_stream = False
        output_stream = None
        with session.device_lock:
            with session.lock:
                if session.cancelled:
                    return
                if session.metadata is None:
                    session.metadata = metadata
                    session.output_stream = self._create_output_stream(
                        session,
                        metadata,
                    )
                    output_stream = session.output_stream
                    start_stream = True
                    logger.info(
                        "First PCM chunk received "
                        "(stage=playback_first_chunk elapsed_seconds=%.3f)",
                        time.monotonic() - session.started_at,
                    )
                elif session.metadata != metadata:
                    raise ValueError(
                        "Audio metadata changed during a playback session"
                    )
        frame_width = chunk.channel_count * chunk.sample_width_bytes
        capacity = self._max_buffer_bytes // frame_width * frame_width
        if capacity < frame_width:
            raise ValueError("Playback buffer must hold at least one audio frame")
        offset = 0
        last_consumed = -1
        last_progress = time.monotonic()
        while offset < len(chunk.pcm_data):
            with session.lock:
                if session.cancelled:
                    raise asyncio.CancelledError
                if session.callback_error is not None:
                    raise RuntimeError("PCM playback device callback failed") from session.callback_error
                if session.finished.is_set():
                    raise RuntimeError("PCM device stopped before producer completion")
                free = capacity - len(session.buffer)
                count = min(free, len(chunk.pcm_data) - offset)
                if count:
                    if offset == 0 and chunk.segment is not None and chunk.segment.sample_offset == 0:
                        session.pending_segments.append((
                            session.total_enqueued_bytes, chunk.segment,
                        ))
                        logger.info(
                            "Segment playback enqueued (stage=segment_enqueue "
                            "response_id=%s segment_id=%d monotonic=%.6f)",
                            chunk.segment.response_id, chunk.segment.segment_id,
                            time.monotonic(),
                        )
                    session.buffer.extend(chunk.pcm_data[offset:offset + count])
                    session.total_enqueued_bytes += count
                    offset += count
                consumed = session.total_consumed_bytes
            if start_stream and output_stream is not None:
                start_stream = False
                start_started_at = time.monotonic()
                logger.info("Starting PCM output device (stage=device_start)")
                try:
                    output_stream.start()
                except Exception:
                    logger.exception(
                        "PCM device start failed "
                        "(stage=device_start elapsed_seconds=%.3f)",
                        time.monotonic() - start_started_at,
                    )
                    raise
                logger.info(
                    "PCM device started "
                    "(stage=device_start elapsed_seconds=%.3f)",
                    time.monotonic() - start_started_at,
                )
            if consumed != last_consumed:
                last_consumed = consumed
                last_progress = time.monotonic()
            if offset < len(chunk.pcm_data):
                if time.monotonic() - last_progress >= self._stall_timeout_seconds:
                    raise TimeoutError("PCM device stalled while applying backpressure")
                await asyncio.sleep(0.005)

    def _create_output_stream(
        self,
        session: _PlaybackSession,
        metadata: tuple[int, int, int],
    ) -> Any:
        sample_rate, channel_count, sample_width = metadata
        frame_width = channel_count * sample_width

        def callback(outdata, frames, _time_info, _status) -> None:
            required = frames * frame_width
            try:
                with session.lock:
                    session.callback_invocations += 1
                    session.last_callback_frames = frames
                    session.last_output_buffer_bytes = len(outdata)
                    if len(outdata) != required:
                        raise ValueError(
                            "PCM output buffer size does not match callback frames"
                        )
                    if session.cancelled:
                        raise sd.CallbackAbort
                    producer_eos = session.input_finished.is_set()
                    if producer_eos:
                        session.callback_observed_eos.set()
                    available = min(required, len(session.buffer))
                    available -= available % frame_width
                    if available:
                        while (
                            session.pending_segments
                            and session.pending_segments[0][0]
                            < session.total_consumed_bytes + available
                        ):
                            _, segment = session.pending_segments.popleft()
                            session.loop.call_soon_threadsafe(
                                self._log_segment_start, segment, time.monotonic(),
                            )
                        outdata[:available] = session.buffer[:available]
                        del session.buffer[:available]
                        session.total_consumed_bytes += available
                    if available < required:
                        outdata[available:required] = bytes(
                            required - available
                        )
                    should_stop = (
                        producer_eos and not session.buffer
                    )
                if should_stop:
                    session.callback_stop_raised.set()
                    raise sd.CallbackStop
            except (sd.CallbackAbort, sd.CallbackStop):
                raise
            except BaseException as error:
                with session.lock:
                    session.callback_exception_count += 1
                    session.callback_error = error
                    session.callback_error_type = type(error).__name__
                try:
                    session.loop.call_soon_threadsafe(session.finished.set)
                except RuntimeError:
                    logger.warning("Playback error arrived after loop shutdown")
                raise sd.CallbackAbort from error

        def finished_callback() -> None:
            if (
                session.callback_stop_raised.is_set()
                and not session.cancelled
            ):
                session.natural_finished_callback.set()
            session.finished_callback_invoked.set()
            try:
                session.loop.call_soon_threadsafe(session.finished.set)
            except RuntimeError:
                logger.warning("Playback completion arrived after loop shutdown")

        return self._output_stream_factory(
            samplerate=sample_rate,
            channels=channel_count,
            dtype=_PCM_FORMATS[sample_width],
            callback=callback,
            finished_callback=finished_callback,
        )

    @staticmethod
    def _log_segment_start(segment: SegmentAudioMetadata, timestamp: float) -> None:
        logger.info(
            "Segment PCM copied to device callback (stage=segment_playback_start "
            "response_id=%s segment_id=%d monotonic=%.6f)",
            segment.response_id, segment.segment_id, timestamp,
        )

    @staticmethod
    def _log_diagnostics(
        session: _PlaybackSession,
        outcome: str,
        elapsed_seconds: float,
    ) -> None:
        with session.lock:
            snapshot = {
                "enqueued_bytes": session.total_enqueued_bytes,
                "consumed_bytes": session.total_consumed_bytes,
                "queued_bytes": len(session.buffer),
                "callback_count": session.callback_invocations,
                "frames_per_callback": session.last_callback_frames,
                "output_buffer_bytes": session.last_output_buffer_bytes,
                "producer_eos": session.input_finished.is_set(),
                "callback_observed_eos": (
                    session.callback_observed_eos.is_set()
                ),
                "callback_stop_raised": session.callback_stop_raised.is_set(),
                "finished_callback_invoked": (
                    session.finished_callback_invoked.is_set()
                ),
                "natural_finished_callback": (
                    session.natural_finished_callback.is_set()
                ),
                "callback_error_type": session.callback_error_type or "none",
                "callback_exception_count": session.callback_exception_count,
                "metadata": session.metadata,
            }

        stream = session.output_stream
        try:
            active = stream.active if stream is not None else False
        except Exception:
            active = "unavailable"
        try:
            stopped = stream.stopped if stream is not None else True
        except Exception:
            stopped = "unavailable"

        logger.info(
            "PCM playback diagnostics (stage=playback_%s elapsed_seconds=%.3f "
            "enqueued_bytes=%d consumed_bytes=%d queued_bytes=%d "
            "callback_count=%d producer_eos=%s callback_stop_raised=%s "
            "callback_observed_eos=%s callback_exception_count=%d "
            "finished_callback_invoked=%s natural_finished_callback=%s "
            "stream_active=%s stream_stopped=%s frames_per_callback=%d "
            "output_buffer_bytes=%d sample_rate_channels_width=%s "
            "callback_error_type=%s)",
            outcome,
            elapsed_seconds,
            snapshot["enqueued_bytes"],
            snapshot["consumed_bytes"],
            snapshot["queued_bytes"],
            snapshot["callback_count"],
            snapshot["producer_eos"],
            snapshot["callback_stop_raised"],
            snapshot["callback_observed_eos"],
            snapshot["callback_exception_count"],
            snapshot["finished_callback_invoked"],
            snapshot["natural_finished_callback"],
            active,
            stopped,
            snapshot["frames_per_callback"],
            snapshot["output_buffer_bytes"],
            snapshot["metadata"],
            snapshot["callback_error_type"],
        )

    async def _wait_for_drain(
        self,
        session: _PlaybackSession,
        output_stream: Any,
    ) -> None:
        started_at = time.monotonic()
        with session.lock:
            queued_bytes = len(session.buffer)
            metadata = session.metadata
            callback_frames = session.last_callback_frames
        if metadata is None:
            return
        sample_rate, channel_count, sample_width = metadata
        frame_width = channel_count * sample_width
        queued_frames = queued_bytes // frame_width
        queued_audio_seconds = queued_frames / sample_rate
        callback_buffer_seconds = callback_frames / sample_rate
        device_latency_seconds = _output_latency_seconds(output_stream)
        pending_device_seconds = max(
            callback_buffer_seconds,
            device_latency_seconds,
        )
        drain_budget_seconds = (
            queued_audio_seconds
            + pending_device_seconds
            + self._drain_margin_seconds
        )
        drain_deadline = started_at + drain_budget_seconds
        last_progress_at = started_at
        stall_deadline = last_progress_at + self._stall_timeout_seconds
        with session.lock:
            last_consumed_bytes = session.total_consumed_bytes

        logger.info(
            "PCM drain deadlines calculated "
            "(stage=playback_deadlines queued_audio_seconds=%.3f "
            "pending_device_seconds=%.3f device_latency_seconds=%.3f "
            "margin_seconds=%.3f "
            "drain_budget_seconds=%.3f stall_timeout_seconds=%.3f "
            "queued_bytes=%d sample_rate=%d channels=%d sample_width=%d)",
            queued_audio_seconds,
            pending_device_seconds,
            device_latency_seconds,
            self._drain_margin_seconds,
            drain_budget_seconds,
            self._stall_timeout_seconds,
            queued_bytes,
            sample_rate,
            channel_count,
            sample_width,
        )

        while not session.finished.is_set():
            now = time.monotonic()
            with session.lock:
                consumed_bytes = session.total_consumed_bytes
            if consumed_bytes > last_consumed_bytes:
                last_consumed_bytes = consumed_bytes
                last_progress_at = now
                stall_deadline = last_progress_at + self._stall_timeout_seconds

            drain_remaining = drain_deadline - now
            stall_remaining = stall_deadline - now
            if drain_remaining <= 0:
                raise TimeoutError(
                    "PCM playback exceeded its duration-aware drain deadline"
                )
            if stall_remaining <= 0:
                raise TimeoutError(
                    "PCM playback exceeded its no-progress stall deadline"
                )

            wait_seconds = min(
                drain_remaining,
                stall_remaining,
                _PLAYBACK_TIMEOUT_POLL_SECONDS,
            )
            try:
                await asyncio.wait_for(
                    session.finished.wait(),
                    timeout=wait_seconds,
                )
            except TimeoutError:
                continue

    async def _release_session(
        self,
        session: _PlaybackSession,
        *,
        abort: bool,
    ) -> None:
        async with self._state_lock:
            if self._active_session is session:
                self._active_session = None
        if abort:
            self._abort_session(session)
            return
        output_stream = session.output_stream
        if output_stream is not None:
            close_started_at = time.monotonic()
            logger.info("Closing PCM output device (stage=device_close)")
            try:
                output_stream.close()
            except Exception:
                logger.exception(
                    "PCM device close failed "
                    "(stage=device_close elapsed_seconds=%.3f)",
                    time.monotonic() - close_started_at,
                )
                raise
            logger.info(
                "PCM device closed "
                "(stage=device_close elapsed_seconds=%.3f)",
                time.monotonic() - close_started_at,
            )

    @staticmethod
    def _abort_session(session: _PlaybackSession) -> None:
        with session.device_lock:
            with session.lock:
                session.cancelled = True
                session.buffer.clear()
                output_stream = session.output_stream
            if output_stream is not None:
                abort_started_at = time.monotonic()
                logger.info("Aborting PCM output device (stage=device_abort)")
                try:
                    output_stream.abort()
                except Exception:
                    logger.exception(
                        "PCM device abort failed "
                        "(stage=device_abort elapsed_seconds=%.3f)",
                        time.monotonic() - abort_started_at,
                    )
                try:
                    output_stream.close()
                except Exception:
                    logger.exception(
                        "PCM device close failed during abort "
                        "(stage=device_close elapsed_seconds=%.3f)",
                        time.monotonic() - abort_started_at,
                    )
                else:
                    logger.info(
                        "PCM device abort and close finished "
                        "(stage=device_abort elapsed_seconds=%.3f)",
                        time.monotonic() - abort_started_at,
                    )


class StreamingResponsePlayer:
    """Coordinates response synthesis and PCM playback as one cancellable unit."""

    def __init__(
        self,
        response_streamer: LLMResponseAudioStreamer,
        playback: PCMPlayback,
    ) -> None:
        self._response_streamer = response_streamer
        self._playback = playback

    async def speak(self, response_text: str) -> None:
        await self._play_stream(
            self._response_streamer.stream_response(response_text)
        )

    async def speak_text(
        self,
        deltas: AsyncIterator[str],
        *,
        segmenter: StreamingTextSegmenter | None = None,
    ) -> None:
        """Play incremental text as one response and one PCM device session."""
        await self._play_stream(
            self._response_streamer.stream_text(deltas, segmenter=segmenter)
        )

    async def _play_stream(self, chunks: AsyncIterator[AudioChunk]) -> None:
        started_at = time.monotonic()
        logger.info("Response audio playback requested (stage=response_start)")
        primary_error: BaseException | None = None
        try:
            await self._playback.play(chunks)
            logger.info(
                "Response audio playback completed "
                "(stage=response_complete elapsed_seconds=%.3f)",
                time.monotonic() - started_at,
            )
        except asyncio.CancelledError as error:
            primary_error = error
            logger.info(
                "Response audio playback cancelled "
                "(stage=response_cancel elapsed_seconds=%.3f)",
                time.monotonic() - started_at,
            )
            raise
        except BaseException as error:
            primary_error = error
            logger.exception(
                "Response audio playback failed "
                "(stage=response_failure elapsed_seconds=%.3f)",
                time.monotonic() - started_at,
            )
            raise
        finally:
            try:
                await chunks.aclose()
            except BaseException:
                logger.exception("Response playback iterator cleanup failed")
                if primary_error is None:
                    raise

    async def interrupt(self) -> None:
        await self._cancel_both()

    async def cancel(self) -> None:
        await self._cancel_both()

    async def shutdown(self) -> None:
        await self._cancel_both()

    async def _cancel_both(self) -> None:
        results = await asyncio.gather(
            self._response_streamer.cancel(),
            self._playback.cancel(),
            return_exceptions=True,
        )
        failures = [
            result for result in results if isinstance(result, BaseException)
        ]
        if failures:
            logger.warning("Streaming voice cancellation cleanup failed")
