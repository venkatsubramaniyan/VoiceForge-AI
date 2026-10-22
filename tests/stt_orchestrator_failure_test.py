
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


class FakeAzureAdapter:
    def __init__(self, on_transcription, on_error):
        self.on_error = on_error
        self.stopped = False

    def start(self):
        return True

    def stop(self):
        self.stopped = True


class FakeDeepgramReturnsFalse:
    def __init__(self, on_transcription, on_error):
        pass

    def start(self):
        return False

    def stop(self):
        pass


class FakeDeepgramRaisesException:
    def __init__(self, on_transcription, on_error):
        pass

    def start(self):
        raise RuntimeError("Simulated Deepgram startup exception")

    def stop(self):
        pass


def run_scenario(deepgram_adapter_class):
    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAzureAdapter,
            "deepgram": deepgram_adapter_class
        }
    )

    assert orchestrator.start_initial_provider() is True

    azure_adapter = orchestrator.current_adapter

    azure_adapter.on_error("Simulated Azure failure")

    decision = orchestrator.process_failure()

    assert decision == "offer_text_input"

    assert azure_adapter.stopped is True
    assert controller.active_provider is None
    assert controller.pending_provider is None
    assert orchestrator.current_adapter is None


def main():
    run_scenario(FakeDeepgramReturnsFalse)
    print("Startup returning False: PASSED")

    run_scenario(FakeDeepgramRaisesException)
    print("Startup raising exception: PASSED")

    print("STT ORCHESTRATOR FAILURE TEST PASSED")


if __name__ == "__main__":
    main()
