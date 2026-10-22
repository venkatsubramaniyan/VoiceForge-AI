
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


class FakeAdapter:
    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        return True

    def stop(self):
        self.stopped = True


def main():
    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAdapter,
            "deepgram": FakeAdapter
        }
    )

    assert orchestrator.start_initial_provider() is True

    azure_adapter = orchestrator.current_adapter

    azure_adapter.on_error(
        "Simulated Azure connection failure"
    )

    decision = orchestrator.process_failure()

    assert decision == "fallback_to_deepgram"

    assert azure_adapter.stopped is True

    assert controller.active_provider == "deepgram"

    assert orchestrator.current_adapter is not azure_adapter

    assert orchestrator.current_adapter.started is True

    print("Azure stopped successfully.")
    print("Deepgram started automatically.")
    print("STT ORCHESTRATOR TEST PASSED")


if __name__ == "__main__":
    main()
