
from voiceforge.stt.models import TranscriptionResult
from voiceforge.stt.transcript_buffer import TranscriptBuffer


def main():
    buffer = TranscriptBuffer()

    buffer.add(TranscriptionResult(
        text="I want to cancel my order",
        is_final=True,
        provider="azure"
    ))

    buffer.add(TranscriptionResult(
        text="but only if it hasn't shipped",
        is_final=False,
        provider="azure"
    ))

    print("Final segments:", buffer.confirmed_text())
    print("Partial before failure:", buffer.partial_text)

    buffer.mark_failed()

    print("Partial after failure:", repr(buffer.partial_text))
    print("Can process request:", buffer.can_process_request())

    assert buffer.confirmed_text() == "I want to cancel my order"
    assert buffer.partial_text == ""
    assert buffer.can_process_request() is False

    print("TRANSCRIPT BUFFER REFACTOR TEST PASSED")


if __name__ == "__main__":
    main()
