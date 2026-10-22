
from voiceforge.stt.controller import STTController
from voiceforge.stt.models import TranscriptionResult


def main():
    controller = STTController()

    controller.transcript_buffer.add(TranscriptionResult(
        text="Cancel order 487",
        is_final=False,
        provider="azure"
    ))

    controller.report_error(
        "azure",
        "Simulated Azure connection failure"
    )

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"
    assert controller.transcript_buffer.partial_text == ""
    assert controller.transcript_buffer.can_process_request() is False
    assert controller.error_queue.empty()

    print("STT CONTROLLER TEST PASSED")


if __name__ == "__main__":
    main()
