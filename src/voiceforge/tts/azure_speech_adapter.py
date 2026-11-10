import asyncio
import logging
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

from dotenv import dotenv_values
import azure.cognitiveservices.speech as speechsdk

from .contracts import (
    AudioChunk,
    TTSCancelledError,
    TTSProviderError,
    TTSSynthesisError,
    segment_context,
)
from .callback_buffer import CallbackBuffer
from .settings import enabled, positive_integer, positive_number
from .text_preprocessor import TextPreprocessor


logger = logging.getLogger(__name__)

DEFAULT_VOICE = "en-IN-PrabhatNeural"
DEFAULT_OUTPUT_FORMAT = "Raw24Khz16BitMonoPcm"

_PCM_FORMAT_SAMPLE_RATES = {
    "Raw8Khz16BitMonoPcm": 8_000,
    "Raw16Khz16BitMonoPcm": 16_000,
    "Raw22050Hz16BitMonoPcm": 22_050,
    "Raw24Khz16BitMonoPcm": 24_000,
    "Raw44100Hz16BitMonoPcm": 44_100,
    "Raw48Khz16BitMonoPcm": 48_000,
}
_WORKER_STOP_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class AzureSpeechTTSConfig:
    subscription_key: str = field(repr=False)
    region: str
    voice: str = DEFAULT_VOICE
    output_format: str = DEFAULT_OUTPUT_FORMAT
    use_ssml: bool = False
    timeout_seconds: float = 60.0
    queue_chunks: int = 64

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0
            or isinstance(self.queue_chunks, bool) or not isinstance(self.queue_chunks, int)
            or self.queue_chunks <= 0
        ):
            raise ValueError("Synthesis timeout and queue capacity must be positive")
        if not self.subscription_key.strip() or not self.region.strip():
            raise ValueError(
                "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION are required"
            )
        if not self.voice.strip():
            raise ValueError("VOICEFORGE_TTS_VOICE must not be empty")
        if self.output_format not in _PCM_FORMAT_SAMPLE_RATES:
            raise ValueError(
                "VOICEFORGE_TTS_OUTPUT_FORMAT must name a supported raw "
                "16-bit mono PCM format"
            )
        if not hasattr(speechsdk.SpeechSynthesisOutputFormat, self.output_format):
            raise ValueError("Configured Azure Speech audio format is unavailable")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AzureSpeechTTSConfig":
        project_root = Path(__file__).resolve().parents[3]
        values = dotenv_values(env_file or project_root / ".env")
        return cls(
            subscription_key=values.get("AZURE_SPEECH_KEY") or "",
            region=values.get("AZURE_SPEECH_REGION") or "",
            voice=values.get("VOICEFORGE_TTS_VOICE") or DEFAULT_VOICE,
            output_format=(
                values.get("VOICEFORGE_TTS_OUTPUT_FORMAT")
                or DEFAULT_OUTPUT_FORMAT
            ),
            use_ssml=enabled("VOICEFORGE_TTS_AZURE_SSML"),
            timeout_seconds=positive_number("VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS", 60),
            queue_chunks=positive_integer("VOICEFORGE_TTS_AZURE_QUEUE_CHUNKS", 64),
        )


@dataclass(frozen=True)
class _StreamFailure:
    error: TTSProviderError


@dataclass(frozen=True)
class _StreamComplete:
    pass


@dataclass(frozen=True)
class _StreamStarted:
    pass


@dataclass(frozen=True)
class WordBoundary:
    text_offset: int
    word_length: int
    audio_offset_seconds: float
    boundary_type: str


_StreamItem: TypeAlias = (
    AudioChunk | _StreamFailure | _StreamComplete | _StreamStarted | WordBoundary
)


class AzureSpeechTTSProvider:
    def __init__(self, config: AzureSpeechTTSConfig | None = None) -> None:
        self.config = config or AzureSpeechTTSConfig.from_env()

    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text)

    def stream_prepared(
        self, text: str, preprocessor: TextPreprocessor,
    ) -> AsyncIterator[AudioChunk]:
        if self.config.use_ssml:
            return self._stream(preprocessor.ssml(text, self.config.voice), ssml=True)
        return self._stream(preprocessor.normalize(text))

    async def _stream(self, text: str, *, ssml: bool = False) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            raise ValueError("Text to synthesize must not be empty")

        loop = asyncio.get_running_loop()
        stream_started_at = time.monotonic()
        synthesis_id = uuid.uuid4().hex
        correlation = segment_context.get()
        queue = CallbackBuffer[_StreamItem](
            self.config.queue_chunks,
            _StreamFailure(TTSSynthesisError(
                "Azure audio callback buffer overflow; synthesis aborted",
            )),
        )
        cancelled = threading.Event()
        started_event_received = threading.Event()
        audio_received = threading.Event()
        callback_failed = threading.Event()
        terminal_lock = threading.Lock()
        terminal_sent = threading.Event()
        terminal_is_complete = False

        try:
            speech_config = speechsdk.SpeechConfig(
                subscription=self.config.subscription_key,
                region=self.config.region,
            )
            speech_config.speech_synthesis_voice_name = self.config.voice
            speech_config.set_speech_synthesis_output_format(
                getattr(
                    speechsdk.SpeechSynthesisOutputFormat,
                    self.config.output_format,
                )
            )
            synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=speech_config,
                audio_config=None,
            )
        except Exception:
            raise TTSProviderError(
                "Unable to initialize Azure Speech synthesis"
            ) from None

        sample_rate = _PCM_FORMAT_SAMPLE_RATES[self.config.output_format]

        def publish(item: _StreamItem) -> None:
            if cancelled.is_set() or loop.is_closed():
                return
            try:
                queue.publish(item)
            except RuntimeError:
                logger.warning("Azure Speech event arrived after stream shutdown")

        def publish_terminal(item: _StreamItem) -> None:
            nonlocal terminal_is_complete
            with terminal_lock:
                if terminal_sent.is_set():
                    if not (
                        isinstance(item, _StreamFailure)
                        and terminal_is_complete
                    ):
                        return
                terminal_sent.set()
                terminal_is_complete = isinstance(item, _StreamComplete)
            publish(item)

        def on_synthesis_started(
            _event: speechsdk.SpeechSynthesisEventArgs,
        ) -> None:
            del _event
            started_event_received.set()
            logger.info(
                "Azure Speech start event received "
                "(stage=synthesis_started elapsed_seconds=%.3f)",
                time.monotonic() - stream_started_at,
            )

        def on_synthesizing(
            event: speechsdk.SpeechSynthesisEventArgs,
        ) -> None:
            if cancelled.is_set() or callback_failed.is_set():
                return
            try:
                audio_data = bytes(event.result.audio_data)
                if not audio_data:
                    return
                chunk = AudioChunk(
                    pcm_data=audio_data,
                    sample_rate_hz=sample_rate,
                    channel_count=1,
                    sample_width_bytes=2,
                )
            except Exception:
                callback_failed.set()
                publish(
                    _StreamFailure(
                        TTSSynthesisError(
                            "Azure Speech produced invalid PCM audio"
                        )
                    )
                )
                return

            is_first_audio = not audio_received.is_set()
            audio_received.set()
            if is_first_audio:
                logger.info(
                    "First Azure PCM audio event received "
                    "(stage=synthesis_first_audio elapsed_seconds=%.3f)",
                    time.monotonic() - stream_started_at,
                )
            for offset in range(0, len(chunk.pcm_data), 16_384):
                publish(chunk.model_copy(update={
                    "pcm_data": chunk.pcm_data[offset:offset + 16_384],
                }))

        def on_synthesis_completed(
            event: speechsdk.SpeechSynthesisEventArgs,
        ) -> None:
            if cancelled.is_set():
                return
            logger.info(
                "Azure Speech completion event received "
                "(stage=synthesis_completion elapsed_seconds=%.3f)",
                time.monotonic() - stream_started_at,
            )
            result = event.result
            if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                publish_terminal(
                    _StreamFailure(
                        TTSSynthesisError(
                            "Azure Speech completion event reported failure"
                        )
                    )
                )
                return
            if not started_event_received.is_set():
                publish_terminal(
                    _StreamFailure(
                        TTSSynthesisError(
                            "Azure Speech completed without a start event"
                        )
                    )
                )
                return
            if callback_failed.is_set():
                return
            if not audio_received.is_set():
                publish_terminal(
                    _StreamFailure(
                        TTSSynthesisError(
                            "Azure Speech completed without returning audio"
                        )
                    )
                )
                return
            publish_terminal(_StreamComplete())

        def on_synthesis_canceled(
            event: speechsdk.SpeechSynthesisEventArgs,
        ) -> None:
            if cancelled.is_set():
                return
            details = event.result.cancellation_details
            if details.reason == speechsdk.CancellationReason.CancelledByUser:
                error = TTSCancelledError(
                    "Azure Speech synthesis was cancelled"
                )
            else:
                error = TTSSynthesisError(
                    "Azure Speech synthesis was cancelled or failed"
                )
            publish_terminal(_StreamFailure(error))

        def on_word_boundary(event: speechsdk.SpeechSynthesisWordBoundaryEventArgs) -> None:
            if cancelled.is_set():
                return
            publish(WordBoundary(
                text_offset=event.text_offset, word_length=event.word_length,
                audio_offset_seconds=event.audio_offset / 10_000_000,
                boundary_type=str(event.boundary_type),
            ))

        event_handlers = (
            ("synthesis_started", on_synthesis_started),
            ("synthesizing", on_synthesizing),
            ("synthesis_completed", on_synthesis_completed),
            ("synthesis_canceled", on_synthesis_canceled),
        )
        if hasattr(synthesizer, "synthesis_word_boundary"):
            event_handlers += (("synthesis_word_boundary", on_word_boundary),)
        connected_signals: list[str] = []
        try:
            for signal_name, handler in event_handlers:
                getattr(synthesizer, signal_name).connect(handler)
                connected_signals.append(signal_name)
        except Exception:
            cancelled.set()
            self._disconnect_signals(synthesizer, tuple(connected_signals))
            raise TTSProviderError(
                "Unable to register Azure Speech event handlers"
            ) from None

        def synthesize() -> None:
            sdk_start_wait_started_at = time.monotonic()
            logger.info(
                "Waiting for Azure SDK start result "
                "(stage=sdk_start_wait elapsed_seconds=%.3f)",
                sdk_start_wait_started_at - stream_started_at,
            )
            try:
                result = (
                    synthesizer.start_speaking_ssml_async(text).get()
                    if ssml else synthesizer.start_speaking_text_async(text).get()
                )
                logger.info(
                    "Azure SDK start call returned "
                    "(stage=sdk_start_wait elapsed_seconds=%.3f)",
                    time.monotonic() - sdk_start_wait_started_at,
                )
                if result.reason == speechsdk.ResultReason.Canceled:
                    if (
                        result.cancellation_details.reason
                        == speechsdk.CancellationReason.CancelledByUser
                    ):
                        raise TTSCancelledError(
                            "Azure Speech synthesis was cancelled"
                        )
                    raise TTSSynthesisError(
                        "Azure Speech synthesis was cancelled or failed"
                    )
                if (
                    result.reason
                    != speechsdk.ResultReason.SynthesizingAudioStarted
                ):
                    raise TTSSynthesisError(
                        "Azure Speech synthesis did not start"
                    )
                publish(_StreamStarted())
            except TTSProviderError as error:
                logger.warning(
                    "Azure SDK start failed "
                    "(stage=sdk_start_wait elapsed_seconds=%.3f "
                    "error_type=%s)",
                    time.monotonic() - sdk_start_wait_started_at,
                    type(error).__name__,
                )
                publish_terminal(_StreamFailure(error))
            except Exception as error:
                logger.warning(
                    "Azure SDK start failed "
                    "(stage=sdk_start_wait elapsed_seconds=%.3f "
                    "error_type=%s)",
                    time.monotonic() - sdk_start_wait_started_at,
                    type(error).__name__,
                )
                publish_terminal(
                    _StreamFailure(
                        TTSSynthesisError(
                            "Azure Speech synthesis could not be started"
                        )
                    )
                )

        worker: asyncio.Future[None] = loop.run_in_executor(None, synthesize)
        start_received = False
        completion_received = False
        finished_normally = False
        cleanup_task: asyncio.Task[None] | None = None

        async def cleanup_once() -> None:
            nonlocal cleanup_task
            cancelled.set()
            if cleanup_task is None:
                cleanup_task = asyncio.create_task(
                    self._stop_and_wait(synthesizer, worker)
                )
                logger.info(
                    "Azure Speech cleanup initiated "
                    "(stage=synthesis_cleanup elapsed_seconds=%.3f)",
                    time.monotonic() - stream_started_at,
                )
            try:
                await asyncio.shield(cleanup_task)
            except Exception:
                logger.warning("Azure Speech cleanup failed")

        try:
            logger.info(
                "Waiting for Azure Speech events "
                "(stage=synthesis_events_wait elapsed_seconds=%.3f)",
                time.monotonic() - stream_started_at,
            )
            while True:
                remaining = self.config.timeout_seconds - (
                    time.monotonic() - stream_started_at
                )
                if remaining <= 0:
                    raise TTSSynthesisError("Azure synthesis deadline exceeded")
                try:
                    item = await asyncio.wait_for(queue.get(), remaining)
                except TimeoutError:
                    raise TTSSynthesisError("Azure synthesis deadline exceeded") from None
                if isinstance(item, _StreamStarted):
                    start_received = True
                    if completion_received:
                        break
                    continue
                if isinstance(item, _StreamComplete):
                    completion_received = True
                    if start_received:
                        break
                    continue
                if isinstance(item, _StreamFailure):
                    await cleanup_once()
                    raise item.error
                if isinstance(item, WordBoundary):
                    logger.info(
                        "Azure word boundary (stage=provider_word_boundary "
                        "synthesis_id=%s segment_key=%s text_offset=%d word_length=%d "
                        "audio_offset_seconds=%.6f boundary_type=%s)",
                        synthesis_id, correlation, item.text_offset, item.word_length,
                        item.audio_offset_seconds, item.boundary_type,
                        extra={
                            "word_boundary": item, "synthesis_id": synthesis_id,
                            "segment_key": correlation,
                        },
                    )
                    continue
                yield item
            worker_wait_started_at = time.monotonic()
            await asyncio.shield(worker)
            finished_normally = True
            logger.info(
                "Azure SDK worker returned "
                "(stage=sdk_worker_completion elapsed_seconds=%.3f)",
                time.monotonic() - worker_wait_started_at,
            )
        except asyncio.CancelledError:
            await cleanup_once()
            raise
        finally:
            cancelled.set()
            try:
                if not finished_normally:
                    await cleanup_once()
            finally:
                self._disconnect_signals(
                    synthesizer,
                    tuple(signal_name for signal_name, _ in event_handlers),
                )

    @staticmethod
    def _disconnect_signals(
        synthesizer: speechsdk.SpeechSynthesizer,
        signal_names: tuple[str, ...],
    ) -> None:
        for signal_name in signal_names:
            try:
                getattr(synthesizer, signal_name).disconnect_all()
            except Exception:
                logger.warning("Azure Speech event cleanup failed")

    async def _stop_and_wait(
        self,
        synthesizer: speechsdk.SpeechSynthesizer,
        worker: asyncio.Future[None],
    ) -> None:
        stop_started_at = time.monotonic()
        logger.info(
            "Requesting Azure Speech stop "
            "(stage=sdk_stop_wait timeout_seconds=%.3f)",
            _WORKER_STOP_TIMEOUT_SECONDS,
        )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    lambda: synthesizer.stop_speaking_async().get()
                ),
                timeout=_WORKER_STOP_TIMEOUT_SECONDS,
            )
            logger.info(
                "Azure Speech stop returned "
                "(stage=sdk_stop_wait elapsed_seconds=%.3f)",
                time.monotonic() - stop_started_at,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Azure Speech stop exceeded its wait limit "
                "(stage=sdk_stop_wait elapsed_seconds=%.3f "
                "timeout_seconds=%.3f)",
                time.monotonic() - stop_started_at,
                _WORKER_STOP_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.exception(
                "Azure Speech stop failed "
                "(stage=sdk_stop_wait elapsed_seconds=%.3f)",
                time.monotonic() - stop_started_at,
            )
        worker_wait_started_at = time.monotonic()
        try:
            await asyncio.wait_for(
                asyncio.shield(worker),
                timeout=_WORKER_STOP_TIMEOUT_SECONDS,
            )
            logger.info(
                "Azure Speech worker stopped "
                "(stage=sdk_worker_shutdown elapsed_seconds=%.3f)",
                time.monotonic() - worker_wait_started_at,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Azure Speech worker did not stop before timeout "
                "(stage=sdk_worker_shutdown elapsed_seconds=%.3f "
                "timeout_seconds=%.3f)",
                time.monotonic() - worker_wait_started_at,
                _WORKER_STOP_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.exception(
                "Azure Speech worker failed during shutdown "
                "(stage=sdk_worker_shutdown elapsed_seconds=%.3f)",
                time.monotonic() - worker_wait_started_at,
            )
