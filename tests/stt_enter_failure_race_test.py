
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


class FakeAzureAdapter:
    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        print("Fake Azure started.")
        return True

    def stop(self):
        print("Fake Azure stopping...")
        self.on_error("Connection failed during shutdown")
        print("Fake Azure stopped.")


class FakeDeepgramAdapter:
    starts = 0

    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        FakeDeepgramAdapter.starts += 1
        print("Fake Deepgram started.")
        return True

    def stop(self):
        print("Fake Deepgram stopped.")


def main():
    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAzureAdapter,
            "deepgram": FakeDeepgramAdapter
        }
    )

    assert orchestrator.start_initial_provider()

    print("Customer pressed Enter.")

    # This simulates the current voice_pipeline.py sequence.
    orchestrator.stop()

    decision = orchestrator.process_failure()

    print("Recovery decision:", decision)
    print("Active provider:", controller.active_provider)
    print("Deepgram start count:", FakeDeepgramAdapter.starts)

    assert FakeDeepgramAdapter.starts == 0, (
        "BUG: Fallback started after customer finished speaking."
    )

    assert controller.transcript_buffer.failed, (
        "BUG: Failed transcript was not invalidated."
    )

    print("STT ENTER FAILURE RACE TEST PASSED")


if __name__ == "__main__":
    main()
