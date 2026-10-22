
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator
from voiceforge.voice_pipeline import process_customer_request


def main():
    controller = STTController(active_provider="deepgram")
    orchestrator = STTOrchestrator(controller)

    print("Starting Deepgram STT...")

    try:
        started = orchestrator.start_initial_provider()

        assert started, "Deepgram startup failed."
        assert controller.active_provider == "deepgram"

        failed_session = controller.active_session_id

        print("Simulating Deepgram connection failure...")

        controller.report_error(
            "deepgram",
            "Controlled Deepgram connection failure",
            failed_session
        )

        decision = orchestrator.process_failure()

        assert decision == "fallback_to_azure", (
            f"Unexpected recovery decision: {decision}"
        )

        assert controller.active_provider == "azure", (
            "Azure was not activated."
        )

        assert controller.active_session_id != failed_session, (
            "Fallback reused the failed session."
        )

        assert controller.transcript_buffer.can_process_request(), (
            "New Azure transcript buffer is invalid."
        )

        print()
        print("Reverse fallback successful.")
        print("Active provider:", controller.active_provider)
        print("Please repeat your COMPLETE request.")

        input(
            "Speak through Azure, then press Enter...\n"
        )

        # Finalize the Azure session before reading its transcript.
        orchestrator.stop()

        assert controller.transcript_buffer.can_process_request(), (
            "Azure recognition failed during shutdown."
        )

        customer_text = (
            controller.transcript_buffer.confirmed_text().strip()
        )

        assert customer_text, (
            "Azure did not produce a final transcript."
        )

        print("Recovered Azure transcript:", customer_text)

        success = process_customer_request(customer_text)

        assert success, "LLM or TTS processing failed."

        print("STT REVERSE RECOVERY TEST PASSED")

    finally:
        orchestrator.stop()


if __name__ == "__main__":
    main()
