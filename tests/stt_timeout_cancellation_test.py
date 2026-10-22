
import threading
import time

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator


class FakeTimeoutAdapter:
    """
    Simulates an STT SDK that reports a startup timeout.
    """

    stop_count = 0

    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        print("Fake Azure starting...")
        raise TimeoutError(
            "Simulated STT connection timeout"
        )

    def stop(self):
        FakeTimeoutAdapter.stop_count += 1
        print("Timed-out adapter cleaned up.")


class FakeCancellationAdapter:
    """
    Simulates an active STT provider that must stop
    when the customer cancels the listening session.
    """

    start_count = 0
    stop_count = 0

    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        FakeCancellationAdapter.start_count += 1
        print("Fake Azure recognition started.")
        return True

    def stop(self):
        FakeCancellationAdapter.stop_count += 1
        print("Fake Azure recognition stopped.")


class FakeFallbackAdapter:
    start_count = 0

    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        FakeFallbackAdapter.start_count += 1
        print("Unexpected fallback started!")
        return True

    def stop(self):
        pass


def test_startup_timeout():
    print()
    print("========== STARTUP TIMEOUT TEST ==========")

    FakeTimeoutAdapter.stop_count = 0

    controller = STTController(
        active_provider="azure"
    )

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeTimeoutAdapter,
            "deepgram": FakeFallbackAdapter,
        },
    )

    try:
        started = orchestrator.start_initial_provider()

        assert started is False
        assert controller.active_provider is None
        assert controller.transcript_buffer.failed
        assert FakeTimeoutAdapter.stop_count == 1

        print("Startup timeout handled safely.")
        print("STT STARTUP TIMEOUT TEST PASSED")

    finally:
        orchestrator.stop()


def test_customer_cancellation():
    print()
    print("========== CANCELLATION TEST ==========")

    FakeCancellationAdapter.start_count = 0
    FakeCancellationAdapter.stop_count = 0
    FakeFallbackAdapter.start_count = 0

    controller = STTController(
        active_provider="azure"
    )

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeCancellationAdapter,
            "deepgram": FakeFallbackAdapter,
        },
    )

    try:
        assert orchestrator.start_initial_provider()

        assert FakeCancellationAdapter.start_count == 1

        print("Customer cancels the listening session.")

        orchestrator.stop()

        assert FakeCancellationAdapter.stop_count == 1
        assert FakeFallbackAdapter.start_count == 0
        assert orchestrator.closed is True

        decision = orchestrator.process_failure()

        assert decision is None
        assert FakeFallbackAdapter.start_count == 0

        print("Cancellation released the adapter.")
        print("No fallback was started.")
        print("STT CANCELLATION TEST PASSED")

    finally:
        orchestrator.stop()


def main():
    test_startup_timeout()
    test_customer_cancellation()

    print()
    print("ALL STT RELIABILITY TESTS PASSED")


if __name__ == "__main__":
    main()
