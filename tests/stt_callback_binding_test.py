
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def create_callbacks(controller, provider, session_id):
    def on_transcription(result):
        controller.receive_transcription(result, session_id)

    def on_error(error_message):
        controller.report_error(
            provider,
            error_message,
            session_id
        )

    return on_transcription, on_error


def main():
    controller = STTController(active_provider="azure")

    azure_session = controller.active_session_id

    azure_transcription, azure_error = create_callbacks(
        controller,
        "azure",
        azure_session
    )

    azure_transcription(TranscriptionResult(
        text="Track order 4874",
        is_final=True,
        provider="azure"
    ))

    assert controller.transcript_buffer.confirmed_text() == "Track order 4874"

    azure_error("Simulated Azure failure")

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"

    deepgram_session = controller.active_session_id

    deepgram_transcription, deepgram_error = create_callbacks(
        controller,
        "deepgram",
        deepgram_session
    )

    azure_transcription(TranscriptionResult(
        text="Cancel order 9999",
        is_final=True,
        provider="azure"
    ))

    deepgram_transcription(TranscriptionResult(
        text="Track order 1234",
        is_final=True,
        provider="deepgram"
    ))

    assert controller.transcript_buffer.confirmed_text() == "Track order 1234"

    azure_error("Delayed Azure error")

    assert controller.process_next_error() is None

    print("STT CALLBACK BINDING TEST PASSED")


if __name__ == "__main__":
    main()
