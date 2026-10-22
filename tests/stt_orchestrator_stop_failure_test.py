
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


class FakeAzureStopFails:
    def __init__(self, on_transcription, on_error):
        self.on_error = on_error
        self.stop_attempted = False

    def start(self):
        return True

    def stop(self):
        self.stop_attempted = True
        raise RuntimeError("Simulated microphone release failure")


class FakeDeepgram:
    start_attempted = False

    def __init__(self, on_transcription, on_error):
        pass

    def start(self):
        FakeDeepgram.start_attempted = True
        return True

    def stop(self):
        pass


def main():
    FakeDeepgram.start_attempted = False

    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAzureStopFails,
            "deepgram": FakeDeepgram,
        }
    )

    assert orchestrator.start_initial_provider() is True

    azure_adapter = orchestrator.current_adapter

    azure_adapter.on_error("Simulated Azure failure")

    decision = orchestrator.process_failure()

    assert decision == "offer_text_input"
    assert azure_adapter.stop_attempted is True
    assert FakeDeepgram.start_attempted is False

    assert controller.active_provider is None
    assert controller.pending_provider is None

    print("Fallback safely aborted after shutdown failure.")
    print("STT ORCHESTRATOR STOP FAILURE TEST PASSED")


if __name__ == "__main__":
    main()
