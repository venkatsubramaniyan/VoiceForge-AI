
import time

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


def main():
    controller = STTController(active_provider="azure")
    orchestrator = STTOrchestrator(controller)

    print("Starting Azure STT...")

    try:
        started = orchestrator.start_initial_provider()

        if not started:
            print("Azure startup failed.")
            return

        print("Azure is listening.")
        print("Simulating Azure connection failure...")

        azure_session = controller.active_session_id

        controller.report_error(
            "azure",
            "Controlled Azure connection failure",
            azure_session
        )

        decision = orchestrator.process_failure()

        assert decision == "fallback_to_deepgram"
        assert controller.active_provider == "deepgram"

        print()
        print("Automatic fallback successful.")
        print("Active provider:", controller.active_provider)
        print("Please repeat your complete request.")

        input(
            "Speak through Deepgram, then press Enter...\n"
        )

        # Deepgram finalization occurs during stop().
        orchestrator.stop()

        assert controller.transcript_buffer.can_process_request()

        customer_text = (
            controller.transcript_buffer.confirmed_text().strip()
        )

        print("Recovered customer transcript:", customer_text)

        assert customer_text, (
            "Deepgram did not produce a final transcript."
        )

        print("STT PIPELINE FALLBACK TEST PASSED")

    finally:
        orchestrator.stop()


if __name__ == "__main__":
    main()
