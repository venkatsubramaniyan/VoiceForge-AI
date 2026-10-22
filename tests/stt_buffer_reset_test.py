
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def main():
    controller = STTController()

    original_buffer = controller.transcript_buffer

    original_buffer.add(TranscriptionResult(
        text="Cancel order 487",
        is_final=False,
        provider="azure"
    ))

    controller.report_error(
        "azure",
        "Simulated Azure failure"
    )

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"
    assert original_buffer.failed is True
    assert original_buffer.partial_text == ""

    assert controller.transcript_buffer is not original_buffer
    assert controller.transcript_buffer.failed is False

    controller.transcript_buffer.add(TranscriptionResult(
        text="Track order 4874",
        is_final=True,
        provider="deepgram"
    ))

    assert controller.transcript_buffer.confirmed_text() == "Track order 4874"
    assert len(controller.failed_buffers) == 1

    print("STT BUFFER RESET TEST PASSED")


if __name__ == "__main__":
    main()
