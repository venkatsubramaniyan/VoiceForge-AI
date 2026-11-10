import asyncio
import logging
import time
from collections.abc import AsyncIterator

from openai import AsyncOpenAI


logger = logging.getLogger(__name__)


class LLMStreamError(RuntimeError):
    """The Responses stream failed, was incomplete, or ended without completion."""


class OpenAIResponseTextSource:
    """Own one SDK stream, not the injected client; yield only output-text deltas."""

    def __init__(self, client: AsyncOpenAI, model: str, instructions: str) -> None:
        if not model.strip():
            raise ValueError("An OpenAI deployment/model is required")
        self._client = client
        self._model = model
        self._instructions = instructions

    async def stream(self, text: str) -> AsyncIterator[str]:
        started_at = time.monotonic()
        stream = None
        primary_error: BaseException | None = None
        first_text = True
        has_text = False
        try:
            stream = await self._client.responses.create(
                model=self._model,
                instructions=self._instructions,
                input=text,
                stream=True,
            )
            async for event in stream:
                # Some injected/upstream iterators may swallow task cancellation.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError
                if event.type == "response.output_text.delta":
                    if event.delta:
                        if first_text:
                            logger.info(
                                "First LLM text delta "
                                "(stage=llm_first_text elapsed_seconds=%.3f)",
                                time.monotonic() - started_at,
                            )
                            first_text = False
                        has_text = has_text or bool(event.delta.strip())
                        yield event.delta
                elif event.type == "response.completed":
                    if event.response.status != "completed":
                        raise LLMStreamError("LLM completion status was not completed")
                    if not has_text:
                        raise LLMStreamError("LLM returned no output text")
                    logger.info(
                        "LLM response completed "
                        "(stage=llm_complete elapsed_seconds=%.3f)",
                        time.monotonic() - started_at,
                    )
                    return
                elif event.type in {"response.failed", "response.incomplete", "error"}:
                    # Do not expose provider messages containing request/private details.
                    raise LLMStreamError(f"LLM stream terminated with {event.type}")
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            raise LLMStreamError("LLM stream ended without a completion event")
        except BaseException as error:
            primary_error = error
            logger.info(
                "LLM stream ended "
                "(stage=llm_end elapsed_seconds=%.3f outcome=%s)",
                time.monotonic() - started_at,
                type(error).__name__,
            )
            raise
        finally:
            if stream is not None:
                try:
                    await stream.close()
                except BaseException:
                    logger.exception("OpenAI response stream cleanup failed")
                    if primary_error is None:
                        raise
