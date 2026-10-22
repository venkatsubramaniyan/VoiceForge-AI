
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

    deepgram_session = controller.pending_session_id

    controller.confirm_provider_started("deepgram")

    assert controller.active_provider == "deepgram"
    assert controller.active_session_id == deepgram_session

    assert controller.pending_provider is None
    assert controller.pending_session_id is None

    controller.report_error(
        "deepgram",
        "Simulated Deepgram failure",
        deepgram_session
    )

    decision = controller.process_next_error()

    assert decision == "offer_text_input"

    assert controller.active_provider is None
    assert controller.pending_provider is None

    print("STT CONTROLLER LIFECYCLE TEST PASSED")


if __name__ == "__main__":
    main()
