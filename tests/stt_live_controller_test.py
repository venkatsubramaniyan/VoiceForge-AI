
import os

from dotenv import load_dotenv

from voiceforge.stt.azure_adapter import AzureSTTAdapter
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter
from voiceforge.stt.controller import STTController


def main():
    load_dotenv()

    provider = os.getenv("STT_PROVIDER", "azure").strip().lower()

    controller = STTController(active_provider=provider)
    session_id = controller.active_session_id

    def on_transcription(result):
        controller.receive_transcription(result, session_id)

        if result.is_final:
            print("CONTROLLER FINAL:", result.text)
        else:
            print("CONTROLLER PARTIAL:", result.text)

    def on_error(error_message):
        controller.report_error(
            provider,
            error_message,
            session_id
        )

    adapters = {
        "azure": AzureSTTAdapter,
        "deepgram": DeepgramSTTAdapter
    }

    if provider not in adapters:
        raise ValueError(f"Unsupported STT provider: {provider}")

    adapter = adapters[provider](
        on_transcription=on_transcription,
        on_error=on_error
    )

    print("Selected provider:", provider)

    try:
        started = adapter.start()

        if started is False:
            print("STT adapter could not start.")
            return

        input("Speak now. Press Enter to stop...\n")

    finally:
        adapter.stop()

    print(
        "Controller confirmed transcript:",
        controller.transcript_buffer.confirmed_text()
    )

    decision = controller.process_next_error()

    if decision is not None:
        print("Recovery decision:", decision)

    print("LIVE STT CONTROLLER INTEGRATION TEST FINISHED")


if __name__ == "__main__":
    main()
