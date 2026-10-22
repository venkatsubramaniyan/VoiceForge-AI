
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def main():
    controller = STTController(active_provider="azure")
    session_id = controller.active_session_id

    controller.receive_transcription(
        TranscriptionResult(
            text="Track order 4874",
            is_final=True,
            provider="azure"
        ),
        session_id
    )

    assert controller.transcript_buffer.confirmed_text() == "Track order 4874"

    controller.report_error(
        "azure",
        "Simulated connection failure",
        session_id
    )

    assert controller.transcript_buffer.failed is True

    controller.receive_transcription(
        TranscriptionResult(
            text="Cancel order 9999",
            is_final=True,
            provider="azure"
        ),
        session_id
    )

    assert controller.transcript_buffer.confirmed_text() == "Track order 4874"
    assert controller.transcript_buffer.can_process_request() is False

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"

    print("STT IMMEDIATE FAILURE TEST PASSED")


if __name__ == "__main__":
    main()
