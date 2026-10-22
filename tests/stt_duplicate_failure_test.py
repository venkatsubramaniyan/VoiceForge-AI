
from voiceforge.stt.controller import STTController


def main():
    controller = STTController(active_provider="azure")
    azure_session = controller.active_session_id

    controller.report_error(
        "azure",
        "Connection lost",
        azure_session
    )

    controller.report_error(
        "azure",
        "Connection lost again",
        azure_session
    )

    assert controller.error_queue.qsize() == 1

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"
    assert controller.active_provider is None
    assert controller.pending_provider == "deepgram"

    controller.report_error(
        "azure",
        "Delayed Azure cancellation",
        azure_session
    )

    assert controller.error_queue.empty()

    print("Duplicate and delayed errors were rejected.")
    print("STT DUPLICATE FAILURE TEST PASSED")


if __name__ == "__main__":
    main()
