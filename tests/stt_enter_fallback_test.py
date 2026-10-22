
import builtins
import queue
import threading
import time
from unittest.mock import patch

from voiceforge.stt.controller import STTController
from voiceforge.stt.orchestrator import STTOrchestrator
from voiceforge.voice_pipeline import wait_for_customer_turn


class FakeAzureAdapter:
    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        print("Fake Azure started.")
        return True

    def stop(self):
        print("Fake Azure stopped.")


class FakeDeepgramAdapter:
    started = threading.Event()
    allow_start = threading.Event()

    def __init__(self, on_transcription, on_error):
        self.on_transcription = on_transcription
        self.on_error = on_error

    def start(self):
        print("Fake Deepgram startup in progress...")
        FakeDeepgramAdapter.started.set()

        if not FakeDeepgramAdapter.allow_start.wait(timeout=5):
            raise TimeoutError("Fake Deepgram startup timed out")

        print("Fake Deepgram started.")
        return True

    def stop(self):
        print("Fake Deepgram stopped.")


def main():
    FakeDeepgramAdapter.started.clear()
    FakeDeepgramAdapter.allow_start.clear()

    controller = STTController(active_provider="azure")

    orchestrator = STTOrchestrator(
        controller,
        adapter_classes={
            "azure": FakeAzureAdapter,
            "deepgram": FakeDeepgramAdapter,
        },
    )

    assert orchestrator.start_initial_provider()

    simulated_input = queue.Queue()
    result = {}

    def fake_input(prompt=""):
        value = simulated_input.get(timeout=5)
        if value == "INTERRUPT":
            raise EOFError()
        return value

    def run_customer_turn():
        try:
            result["completed"] = wait_for_customer_turn(
                controller,
                orchestrator,
            )
        except Exception as error:
            result["error"] = error

    try:
        with patch.object(builtins, "input", side_effect=fake_input):
            worker = threading.Thread(target=run_customer_turn)
            worker.start()

            # Allow the console reader to begin waiting.
            time.sleep(0.2)

            print()
            print("Simulating Azure failure...")

            controller.report_error(
                "azure",
                "Controlled failure during customer turn",
                controller.active_session_id,
            )

            assert FakeDeepgramAdapter.started.wait(timeout=5), (
                "Fallback did not begin."
            )

            print("Sending Enter while fallback is in progress.")
            simulated_input.put("")

            # Allow the stale Enter to reach the console reader.
            time.sleep(0.2)

            print("Allowing Deepgram startup to complete.")
            FakeDeepgramAdapter.allow_start.set()

            time.sleep(0.5)

            assert worker.is_alive(), (
                "BUG: Old Enter prematurely completed the "
                "replacement provider's customer turn."
            )

            print("Old Enter did not complete the new session.")

            print("Sending fresh Enter for Deepgram.")
            simulated_input.put("")

            worker.join(timeout=5)

            assert not worker.is_alive(), (
                "Fresh Enter did not complete the customer turn."
            )

            assert "error" not in result, result.get("error")
            assert result["completed"] is True

            print("STT ENTER FALLBACK TEST PASSED")

    finally:
        FakeDeepgramAdapter.allow_start.set()
        simulated_input.put("INTERRUPT")
        orchestrator.stop()


if __name__ == "__main__":
    main()
