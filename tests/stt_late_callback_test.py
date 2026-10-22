
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def main():
    controller = STTController(active_provider="azure")

    controller.report_error(
        "azure",
        "Simulated Azure connection failure"
    )

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"
    assert controller.active_provider == "deepgram"

    controller.receive_transcription(TranscriptionResult(
        text="Cancel order 487",
        is_final=True,
        provider="azure"
    ))

    assert controller.transcript_buffer.confirmed_text() == ""

    controller.receive_transcription(TranscriptionResult(
        text="Track order 4874",
        is_final=True,
        provider="deepgram"
    ))

    assert (
        controller.transcript_buffer.confirmed_text()
        == "Track order 4874"
    )

    print("STT LATE CALLBACK PROTECTION TEST PASSED")


if __name__ == "__main__":
    main()
