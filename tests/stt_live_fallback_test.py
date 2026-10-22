
import os
import time

from dotenv import load_dotenv

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


def main():
    load_dotenv()

    initial_provider = os.getenv(
        "STT_PROVIDER", "azure"
    ).strip().lower()

    controller = STTController(
        active_provider=initial_provider
    )

    orchestrator = STTOrchestrator(controller)

    if not orchestrator.start_initial_provider():
        print("Initial STT provider could not start.")
        print("Offer text input instead.")
        return

    print("Initial provider:", controller.active_provider)
    print("Speak a short sentence.")

    input(
        "\nPress Enter to simulate a provider failure...\n"
    )

    failed_provider = controller.active_provider
    failed_session = controller.active_session_id

    controller.report_error(
        failed_provider,
        "Controlled live fallback test",
        failed_session
    )

    decision = orchestrator.process_failure()

    if decision == "offer_text_input":
        print("Voice recognition unavailable.")
        print("Offer text input instead.")
        return

    print("Active provider after fallback:",
          controller.active_provider)

    print("Please repeat your request using the new provider.")

    input("\nPress Enter to finish recognition...\n")

    orchestrator.stop()

    print(
        "Final confirmed transcript:",
        controller.transcript_buffer.confirmed_text()
    )

    print("LIVE STT FALLBACK TEST FINISHED")


if __name__ == "__main__":
    main()
