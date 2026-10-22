
import os
import queue
import threading

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
import azure.cognitiveservices.speech as speechsdk

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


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


def process_customer_request(customer_text):
    """
    Process confirmed speech with GPT-5-mini and Azure TTS.
    """
    load_dotenv()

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


def main():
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
