from time import perf_counter
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from voiceforge.tts.llm_text_source import OpenAIResponseTextSource


async def live_script(
    text: str, values: dict, telemetry: dict, origin: float,
) -> AsyncIterator[str]:
    """Optional extra paid model call; synthetic script only, no guarded drafts."""
    for key in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"):
        if not values.get(key):
            raise ValueError(f"{key} is required for the optional LLM benchmark")
    client = AsyncOpenAI(
        api_key=values["AZURE_OPENAI_API_KEY"], base_url=values["AZURE_OPENAI_ENDPOINT"],
        max_retries=0,
    )
    source = OpenAIResponseTextSource(
        client, values["AZURE_OPENAI_DEPLOYMENT"],
        "Repeat the supplied synthetic speech script verbatim. Return only the script, "
        "without quotation marks, commentary, rewriting, or formatting changes.",
    ).stream(text)
    primary: BaseException | None = None
    try:
        async for delta in source:
            if telemetry.get("first_llm_delta_seconds") is None:
                telemetry["first_llm_delta_seconds"] = perf_counter() - origin
            yield delta
        telemetry["client_llm_complete_seconds"] = perf_counter() - origin
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            await source.aclose()
        except BaseException as error:
            telemetry.setdefault("cleanup_error_types", []).append(type(error).__name__)
            if primary is None:
                primary = error
                raise
        finally:
            try:
                await client.close()
                telemetry["llm_client_closed"] = True
            except BaseException as error:
                telemetry["llm_client_closed"] = False
                telemetry.setdefault("cleanup_error_types", []).append(type(error).__name__)
                if primary is None:
                    raise
