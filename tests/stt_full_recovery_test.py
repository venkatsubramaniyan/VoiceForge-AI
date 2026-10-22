
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator
from voiceforge.voice_pipeline import process_customer_request


def main():
    controller = STTController(active_provider="azure")
    orchestrator = STTOrchestrator(controller)

    print("Starting Azure STT...")

    try:
        started = orchestrator.start_initial_provider()

        if not started:
            print("Azure startup failed.")
            return

        azure_session = controller.active_session_id

        print("Simulating Azure connection failure...")

        controller.report_error(
            "azure",
            "Controlled Azure failure",
            azure_session
        )

        decision = orchestrator.process_failure()

        assert decision == "fallback_to_deepgram"
        assert controller.active_provider == "deepgram"

        print("Fallback successful.")
        print("Please repeat your COMPLETE request.")

        input("Speak through Deepgram, then press Enter...\n")

        # Deepgram finalization happens during stop().
        orchestrator.stop()

        # Do not process an incomplete or failed transcript.
        assert controller.transcript_buffer.can_process_request()

        customer_text = (
            controller.transcript_buffer.confirmed_text().strip()
        )

        assert customer_text, "No final Deepgram transcript."

        print("Recovered transcript:", customer_text)

        success = process_customer_request(customer_text)

        assert success, "LLM or TTS processing failed."

        print("STT FULL RECOVERY TEST PASSED")

    finally:
        orchestrator.stop()


if __name__ == "__main__":
    main()
