
import asyncio
import logging
import os
import queue
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from openai import AsyncOpenAI, OpenAI, OpenAIError
import azure.cognitiveservices.speech as speechsdk

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator
from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSProvider
from voiceforge.tts.interruption import StreamingInterruptionHandle
from voiceforge.tts.llm_text_source import OpenAIResponseTextSource
from voiceforge.tts.playback import (
    PCMPlayback,
    StreamingResponsePlayer,
)
from voiceforge.tts.response_streamer import LLMResponseAudioStreamer
from voiceforge.tts.provider_factory import create_tts_provider
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator


logger = logging.getLogger(__name__)


VOICE_INSTRUCTIONS = (
    "You are VoiceForge AI, a friendly Indian e-commerce "
    "voice support assistant. "
    "Give concise, natural spoken responses. "
    "For routine questions, target 25 to 45 words, "
    "using two or three short sentences. "
    "Avoid bullet points, numbered lists, and lengthy explanations. "
    "Ask at most one follow-up question. "
    "Do not invent order status, refund timelines, "
    "or company policies. "
    "You do not have access to live order systems, "
    "customer accounts, or refund tools. "
    "Never claim to have checked an order or performed an action."
)


def wait_for_customer_turn(controller, orchestrator):
    """
    One console input reader for the entire customer turn.

    STT failures are handled on the main thread.
    After fallback, a new Enter is required.
    """
    input_events = queue.Queue()
    input_permission = threading.Event()
    input_permission.set()
    reader_finished = threading.Event()

    def console_reader():
        while not reader_finished.is_set():
            input_permission.wait()

            if reader_finished.is_set():
                break

            try:
                input()
                input_events.put("finished")
                input_permission.clear()

            except (EOFError, KeyboardInterrupt):
                input_events.put("interrupted")
                break

    reader = threading.Thread(
        target=console_reader,
        daemon=True
    )
    reader.start()

    print("Speak your question.")
    print("Press Enter when you finish speaking...")

    try:
        while True:
            decision = orchestrator.process_failure()

            if decision is not None:
                if decision.startswith("fallback_to_"):
                    if controller.active_provider is None:
                        print("Fallback could not be activated.")
                        return False

                    # Discard Enter events captured before recovery.
                    while True:
                        try:
                            input_events.get_nowait()
                        except queue.Empty:
                            break

                    print()
                    print("Speech recognition provider changed.")
                    print("Please repeat your COMPLETE request.")
                    print("Press Enter when finished.")

                    input_permission.set()
                    continue

                print("Speech recognition is unavailable.")
                print("Please use text input instead.")
                return False

            try:
                event = input_events.get(timeout=0.1)
            except queue.Empty:
                continue

            if event == "interrupted":
                print("Speech input interrupted.")
                return False

            if event == "finished":
                # Process any failure already reported.
                decision = orchestrator.process_failure()

                if decision is not None:
                    if decision.startswith("fallback_to_"):
                        if controller.active_provider is None:
                            return False

                        print()
                        print("Provider changed during turn completion.")
                        print("Please repeat your COMPLETE request.")
                        print("Press Enter when finished.")

                        input_permission.set()
                        continue

                    return False

                if controller.transcript_buffer.failed:
                    print("STT session failed before completion.")
                    return False

                return True

    finally:
        reader_finished.set()
        input_permission.set()


def process_customer_request(
    customer_text,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
):
    """
    Process confirmed speech with GPT-5-mini and Azure TTS.
    """
    load_dotenv()

    output_mode = os.getenv(
        "VOICEFORGE_TTS_OUTPUT_MODE", "legacy"
    ).strip().lower()
    if output_mode not in {"legacy", "streaming"}:
        print("Invalid VOICEFORGE_TTS_OUTPUT_MODE; use legacy or streaming.")
        return False

    incremental_setting = dotenv_values(
        Path(__file__).resolve().parents[2] / ".env"
    ).get("VOICEFORGE_LLM_TEXT_STREAMING", "0")
    if output_mode == "streaming" and incremental_setting not in {"0", "1"}:
        print("Invalid VOICEFORGE_LLM_TEXT_STREAMING; use 0 or 1.")
        return False
    if output_mode == "streaming" and incremental_setting == "1":
        print("Customer:", customer_text)
        print("Streaming LLM text and voice response...")
        try:
            run_incremental_response(
                customer_text, interruption_handle=interruption_handle
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("Voice response interrupted.")
            return False
        except Exception as error:
            print("Incremental voice response failed.")
            print("Error type:", type(error).__name__)
            logger.exception("Incremental voice response failed")
            return False
        print("Voice response completed.")
        return True

    llm_client = OpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        base_url=os.getenv("AZURE_OPENAI_ENDPOINT")
    )

    speech_config = speechsdk.SpeechConfig(
        subscription=os.getenv("AZURE_SPEECH_KEY"),
        region=os.getenv("AZURE_SPEECH_REGION")
    )

    print("Customer:", customer_text)

    try:
        response = llm_client.responses.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            instructions=VOICE_INSTRUCTIONS,
            input=customer_text
        )

        assistant_text = response.output_text.strip()

    except OpenAIError as error:
        print("LLM request failed.")
        print("Error type:", type(error).__name__)
        return False

    if not assistant_text:
        print("LLM returned an empty response.")
        return False

    print("VoiceForge AI:", assistant_text)

    if output_mode == "streaming":
        print("Streaming voice response...")
        started_at = time.monotonic()
        try:
            if interruption_handle is None:
                run_streaming_response(assistant_text)
            else:
                run_streaming_response(
                    assistant_text, interruption_handle=interruption_handle
                )
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("Voice response interrupted.")
            return False
        except Exception as error:
            print("Streaming voice response failed.")
            print("Error type:", type(error).__name__)
            logger.exception(
                "Streaming voice response failed "
                "(stage=pipeline_streaming elapsed_seconds=%.3f)",
                time.monotonic() - started_at,
            )
            return False
        print("Voice response completed.")
        return True

    speech_config.speech_synthesis_voice_name = (
        "en-IN-PrabhatNeural"
    )

    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=speechsdk.audio.AudioOutputConfig(
            use_default_speaker=True
        )
    )

    print("Speaking response...")

    tts_result = synthesizer.speak_text_async(
        assistant_text
    ).get()

    if (
        tts_result.reason
        == speechsdk.ResultReason.SynthesizingAudioCompleted
    ):
        print("Voice response completed.")
        return True

    if tts_result.reason == speechsdk.ResultReason.Canceled:
        cancellation = tts_result.cancellation_details

        print("Voice synthesis canceled.")
        print("Reason:", cancellation.reason)

        if cancellation.error_details:
            print("Error details:", cancellation.error_details)

        return False

    print("Unexpected voice synthesis result.")
    return False


async def speak_streaming_response(
    assistant_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
) -> None:
    """Run incremental synthesis and playback on the current asyncio loop."""
    await _speak_response(assistant_text, interruption_handle)


async def _speak_response(
    response: str | AsyncIterator[str],
    interruption_handle: StreamingInterruptionHandle | None,
) -> None:
    setup_started_at = time.monotonic()
    provider = create_tts_provider(azure_factory=AzureSpeechTTSProvider)
    orchestrator = TTSStreamOrchestrator(provider)
    response_streamer = LLMResponseAudioStreamer(orchestrator)
    playback = PCMPlayback()
    player = StreamingResponsePlayer(response_streamer, playback)
    logger.info(
        "Streaming TTS components initialized "
        "(stage=component_setup elapsed_seconds=%.3f)",
        time.monotonic() - setup_started_at,
    )

    async def play_response() -> None:
        speech_started_at = time.monotonic()
        primary_error: BaseException | None = None
        try:
            if isinstance(response, str):
                await player.speak(response)
            else:
                await player.speak_text(response)
        except BaseException as error:
            primary_error = error
            raise
        finally:
            shutdown_started_at = time.monotonic()
            try:
                await player.shutdown()
            except Exception:
                logger.exception("Streaming TTS shutdown failed")
                if primary_error is None:
                    raise
            logger.info(
                "Streaming TTS shutdown finished "
                "(stage=pipeline_shutdown elapsed_seconds=%.3f "
                "speech_elapsed_seconds=%.3f)",
                time.monotonic() - shutdown_started_at,
                time.monotonic() - speech_started_at,
            )

    if interruption_handle is None:
        await play_response()
    else:
        task = asyncio.create_task(play_response())
        with interruption_handle.track(task):
            await task


async def speak_incremental_response(
    customer_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
    client: AsyncOpenAI | None = None,
) -> None:
    """Stream direct, unguarded LLM output; injected clients remain caller-owned."""
    async def generate_and_speak() -> None:
        owned_client = client is None
        llm = client if client is not None else AsyncOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
        )
        deltas: AsyncIterator[str] | None = None
        primary_error: BaseException | None = None
        try:
            source = OpenAIResponseTextSource(
                llm, os.getenv("AZURE_OPENAI_DEPLOYMENT") or "", VOICE_INSTRUCTIONS
            )
            deltas = source.stream(customer_text)
            await _speak_response(deltas, None)
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                if deltas is not None:
                    await deltas.aclose()
            except BaseException as error:
                logger.exception("Incremental LLM text cleanup failed")
                if primary_error is None:
                    primary_error = error
                    raise
            finally:
                if owned_client:
                    try:
                        await llm.close()
                    except BaseException:
                        logger.exception("Incremental LLM client cleanup failed")
                        if primary_error is None:
                            raise

    if interruption_handle is None:
        await generate_and_speak()
    else:
        task = asyncio.create_task(generate_and_speak())
        with interruption_handle.track(task):
            await task


def run_incremental_response(
    customer_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
) -> None:
    """Synchronous entry point using the same managed asyncio boundary."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            speak_incremental_response(
                customer_text, interruption_handle=interruption_handle
            )
        )
    raise RuntimeError(
        "Incremental LLM playback cannot run synchronously inside an active event loop; "
        "await speak_incremental_response() instead"
    )


def run_streaming_response(
    assistant_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
) -> None:
    """Bridge the synchronous console pipeline to managed async TTS."""
    bridge_started_at = time.monotonic()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        logger.info("Starting synchronous TTS bridge (stage=sync_bridge_wait)")
        try:
            if interruption_handle is None:
                return asyncio.run(speak_streaming_response(assistant_text))
            return asyncio.run(
                speak_streaming_response(
                    assistant_text, interruption_handle=interruption_handle
                )
            )
        finally:
            logger.info(
                "Synchronous TTS bridge returned "
                "(stage=sync_bridge_wait elapsed_seconds=%.3f)",
                time.monotonic() - bridge_started_at,
            )
    raise RuntimeError(
        "Streaming TTS cannot run synchronously inside an active event loop; "
        "await speak_streaming_response() instead"
    )


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()

    provider = os.getenv(
        "STT_PROVIDER", "azure"
    ).strip().lower()

    controller = STTController(active_provider=provider)
    orchestrator = STTOrchestrator(controller)

    print("Selected STT provider:", provider)

    try:
        started = orchestrator.start_initial_provider()

        if not started:
            print("Speech recognition could not start.")
            print("Please use text input instead.")
            return

        completed = wait_for_customer_turn(
            controller,
            orchestrator
        )

        if not completed:
            return

    finally:
        orchestrator.stop()

    if controller.transcript_buffer.failed:
        print("STT failed during shutdown.")
        print("The request will not be processed.")
        return

    if not controller.transcript_buffer.can_process_request():
        print("Speech recognition failed.")
        return

    customer_text = (
        controller.transcript_buffer.confirmed_text().strip()
    )

    if not customer_text:
        print("No recognizable speech detected.")
        return

    process_customer_request(customer_text)


if __name__ == "__main__":
    main()
