import asyncio
import logging
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from openai import APITimeoutError, AsyncOpenAI

from .contracts import AudioChunk, TTSSynthesisError


logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "alloy"
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_INPUT_CHARACTERS = 4096
NETWORK_CHUNK_BYTES = 4096
PCM_SAMPLE_RATE_HZ = 24_000
PCM_CHANNEL_COUNT = 1
PCM_SAMPLE_WIDTH_BYTES = 2

_TIMEOUT_ERROR_MESSAGE = "OpenAI-compatible TTS request timed out"
_REQUEST_ERROR_MESSAGE = "OpenAI-compatible TTS request failed"
_NO_AUDIO_ERROR_MESSAGE = "OpenAI-compatible TTS returned no audio"
_TRUNCATED_PCM_ERROR_MESSAGE = (
    "OpenAI-compatible TTS returned a truncated PCM sample"
)


@dataclass(frozen=True)
class OpenAISpeechTTSConfig:
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    voice: str = DEFAULT_VOICE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("VOICEFORGE_OPENAI_TTS_API_KEY is required")
        if not self.base_url.strip():
            raise ValueError("VOICEFORGE_OPENAI_TTS_BASE_URL must not be empty")
        if not self.model.strip():
            raise ValueError("VOICEFORGE_OPENAI_TTS_MODEL must not be empty")
        if not self.voice.strip():
            raise ValueError("VOICEFORGE_OPENAI_TTS_VOICE must not be empty")
        if (
            not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError(
                "VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS must be positive"
            )

    @classmethod
    def from_env(cls) -> "OpenAISpeechTTSConfig":
        project_root = Path(__file__).resolve().parents[3]
        values = dotenv_values(project_root / ".env", interpolate=False)
        timeout_value = (
            values.get("VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS")
            or str(DEFAULT_TIMEOUT_SECONDS)
        )
        try:
            timeout_seconds = float(timeout_value)
        except (TypeError, ValueError):
            raise ValueError(
                "VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS must be a number"
            ) from None

        return cls(
            api_key=values.get("VOICEFORGE_OPENAI_TTS_API_KEY") or "",
            base_url=(
                values.get("VOICEFORGE_OPENAI_TTS_BASE_URL")
                or DEFAULT_BASE_URL
            ),
            model=values.get("VOICEFORGE_OPENAI_TTS_MODEL") or DEFAULT_MODEL,
            voice=values.get("VOICEFORGE_OPENAI_TTS_VOICE") or DEFAULT_VOICE,
            timeout_seconds=timeout_seconds,
        )


class OpenAISpeechTTSProvider:
    """Stream PCM under an overall deadline including downstream yield pauses.

    The configured timeout covers request opening and audio reads. Time spent
    by the consumer between yielded chunks also counts; expiry is reported
    when the consumer resumes the iterator. Response and owned-client cleanup
    run outside that deadline.
    """

    def __init__(
        self,
        config: OpenAISpeechTTSConfig | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.config = config or OpenAISpeechTTSConfig.from_env()
        self._client = client

    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text)

    async def _stream(self, text: str) -> AsyncIterator[AudioChunk]:
        if not text.strip():
            raise ValueError("Text to synthesize must not be empty")
        if len(text) > MAX_INPUT_CHARACTERS:
            raise ValueError(
                f"Text to synthesize must not exceed {MAX_INPUT_CHARACTERS} "
                "characters"
            )

        client = self._client
        owns_client = client is None
        primary_error: BaseException | None = None
        deadline = (
            asyncio.get_running_loop().time() + self.config.timeout_seconds
        )
        try:
            if client is None:
                client = AsyncOpenAI(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url,
                )
            response_stream = self._stream_response(client, text, deadline)
            try:
                async for chunk in response_stream:
                    yield chunk
            finally:
                await response_stream.aclose()
        except asyncio.CancelledError as error:
            primary_error = error
            raise
        except GeneratorExit as error:
            primary_error = error
            raise
        except TTSSynthesisError as error:
            primary_error = error
            raise
        except (APITimeoutError, TimeoutError) as error:
            primary_error = error
            raise TTSSynthesisError(_TIMEOUT_ERROR_MESSAGE) from None
        except Exception as error:
            primary_error = error
            raise TTSSynthesisError(_REQUEST_ERROR_MESSAGE) from None
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if owns_client and client is not None:
                await self._close_client(client, primary_error)

    async def _stream_response(
        self,
        client: AsyncOpenAI,
        text: str,
        deadline: float,
    ) -> AsyncIterator[AudioChunk]:
        context = client.audio.speech.with_streaming_response.create(
            input=text,
            model=self.config.model,
            voice=self.config.voice,
            response_format="pcm",
            timeout=self.config.timeout_seconds,
        )
        response = None
        primary_error: BaseException | None = None
        try:
            response = await asyncio.wait_for(
                context.__aenter__(),
                timeout=self._remaining_timeout(deadline),
            )
            chunks = self._reframe_pcm(
                response.iter_bytes(chunk_size=NETWORK_CHUNK_BYTES),
                deadline,
            )
            async for chunk in chunks:
                yield chunk
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if response is not None:
                try:
                    await context.__aexit__(
                        type(primary_error) if primary_error is not None else None,
                        primary_error,
                        (
                            primary_error.__traceback__
                            if primary_error is not None
                            else None
                        ),
                    )
                except BaseException:
                    if primary_error is None:
                        raise
                    logger.warning("OpenAI-compatible TTS response cleanup failed")

    @staticmethod
    async def _reframe_pcm(
        network_chunks: AsyncIterator[bytes],
        deadline: float,
    ) -> AsyncIterator[AudioChunk]:
        trailing_byte = bytearray()
        audio_received = False
        iterator = aiter(network_chunks)

        while True:
            try:
                network_chunk = await asyncio.wait_for(
                    anext(iterator),
                    timeout=OpenAISpeechTTSProvider._remaining_timeout(
                        deadline
                    ),
                )
            except StopAsyncIteration:
                break
            if not isinstance(network_chunk, (bytes, bytearray, memoryview)):
                raise TTSSynthesisError(_REQUEST_ERROR_MESSAGE)
            if not network_chunk:
                continue
            audio_received = True
            try:
                data = memoryview(network_chunk).cast("B")
            except (TypeError, ValueError):
                raise TTSSynthesisError(_REQUEST_ERROR_MESSAGE) from None
            offset = 0

            if trailing_byte:
                trailing_byte.append(data[0])
                offset = 1
                OpenAISpeechTTSProvider._ensure_before_deadline(deadline)
                yield AudioChunk(
                    pcm_data=bytes(trailing_byte),
                    sample_rate_hz=PCM_SAMPLE_RATE_HZ,
                    channel_count=PCM_CHANNEL_COUNT,
                    sample_width_bytes=PCM_SAMPLE_WIDTH_BYTES,
                )
                trailing_byte.clear()
                OpenAISpeechTTSProvider._ensure_before_deadline(deadline)

            while offset < len(data):
                remaining = len(data) - offset
                even_length = min(NETWORK_CHUNK_BYTES, remaining & ~1)
                if even_length:
                    OpenAISpeechTTSProvider._ensure_before_deadline(deadline)
                    yield AudioChunk(
                        pcm_data=bytes(data[offset : offset + even_length]),
                        sample_rate_hz=PCM_SAMPLE_RATE_HZ,
                        channel_count=PCM_CHANNEL_COUNT,
                        sample_width_bytes=PCM_SAMPLE_WIDTH_BYTES,
                    )
                    offset += even_length
                    OpenAISpeechTTSProvider._ensure_before_deadline(deadline)
                else:
                    trailing_byte.append(data[offset])
                    offset += 1

        if not audio_received:
            raise TTSSynthesisError(_NO_AUDIO_ERROR_MESSAGE)
        if trailing_byte:
            raise TTSSynthesisError(_TRUNCATED_PCM_ERROR_MESSAGE)

    @staticmethod
    def _remaining_timeout(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError
        return remaining

    @staticmethod
    def _ensure_before_deadline(deadline: float) -> None:
        if deadline - asyncio.get_running_loop().time() <= 0:
            raise TimeoutError

    @staticmethod
    async def _close_client(
        client: AsyncOpenAI,
        primary_error: BaseException | None,
    ) -> None:
        close_task = asyncio.create_task(client.close())
        try:
            await asyncio.shield(close_task)
        except asyncio.CancelledError:
            if primary_error is None:
                try:
                    await close_task
                except BaseException:
                    logger.warning("OpenAI-compatible TTS client cleanup failed")
                raise
            try:
                await close_task
            except BaseException:
                logger.warning("OpenAI-compatible TTS client cleanup failed")
        except BaseException:
            if primary_error is None:
                raise TTSSynthesisError(
                    "OpenAI-compatible TTS client cleanup failed"
                ) from None
            logger.warning("OpenAI-compatible TTS client cleanup failed")
