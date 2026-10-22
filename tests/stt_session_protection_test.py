
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def main():
    controller = STTController(active_provider="azure")

    old_session_id = controller.active_session_id

    controller.report_error(
        "azure",
        "Simulated Azure failure",
        old_session_id
    )

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"

    new_session_id = controller.active_session_id

    assert new_session_id != old_session_id

    controller.receive_transcription(
        TranscriptionResult(
            text="Cancel order 487",
            is_final=True,
            provider="azure"
        ),
        old_session_id
    )

    assert controller.transcript_buffer.confirmed_text() == ""

    controller.receive_transcription(
        TranscriptionResult(
            text="Track order 4874",
            is_final=True,
            provider="deepgram"
        ),
        new_session_id
    )

    assert (
        controller.transcript_buffer.confirmed_text()
        == "Track order 4874"
    )

    controller.report_error(
        "azure",
        "Delayed error from old session",
        old_session_id
    )

    stale_decision = controller.process_next_error()

    assert stale_decision is None
    assert controller.active_provider == "deepgram"

    print("STT SESSION PROTECTION TEST PASSED")


if __name__ == "__main__":
    main()
