
from voiceforge.stt.controller import STTController


def main():
    controller = STTController(active_provider="azure")

    azure_session = controller.active_session_id

    controller.report_error(
        "azure",
        "Simulated Azure failure",
        azure_session
    )

    decision = controller.process_next_error()

    assert decision == "fallback_to_deepgram"
    assert controller.active_provider is None
    assert controller.pending_provider == "deepgram"

    controller.reject_provider_startup()

    assert controller.active_provider is None
    assert controller.active_session_id is None
    assert controller.pending_provider is None
    assert controller.pending_session_id is None

    print("Failed Deepgram startup did not activate a provider.")
    print("STT FALLBACK STARTUP FAILURE TEST PASSED")


if __name__ == "__main__":
    main()
