
from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator
from voiceforge.stt.models import TranscriptionResult


class FakeAzureAdapter:
    def __init__(self, on_transcription, on_error):
        self.on_error = on_error

    def start(self):
        return True

    def stop(self):
        pass


class FakeDeepgramEarlyCallback:
    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription

    def start(self):
        self.on_transcription(
            TranscriptionResult(
                text="Premature order cancellation",
                is_final=True,
                provider="deepgram"
            )
        )
        return True

    def stop(self):
        pass


def main():
    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAzureAdapter,
            "deepgram": FakeDeepgramEarlyCallback,
        }
    )

    assert orchestrator.start_initial_provider() is True

    azure_adapter = orchestrator.current_adapter
    azure_adapter.on_error("Simulated Azure failure")

    decision = orchestrator.process_failure()

    assert decision == "fallback_to_deepgram"
    assert controller.active_provider == "deepgram"

    assert controller.transcript_buffer.confirmed_text() == ""

    print("Premature Deepgram transcription was rejected.")
    print("STT FALLBACK EARLY CALLBACK TEST PASSED")


if __name__ == "__main__":
    main()
