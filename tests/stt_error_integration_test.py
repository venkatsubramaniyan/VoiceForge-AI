
import queue
import threading

from voiceforge.stt.failure_coordinator import STTFailureCoordinator


error_queue = queue.Queue()
coordinator = STTFailureCoordinator()


def on_stt_error(provider, error_message):
    error_queue.put((provider, error_message))


def simulate_azure_failure():
    on_stt_error(
        "azure",
        "Azure STT connection failed"
    )


def main():
    worker = threading.Thread(
        target=simulate_azure_failure
    )
    worker.start()

    provider, error_message = error_queue.get(timeout=3)

    print("Provider:", provider)
    print("Error:", error_message)

    decision = coordinator.handle_failure(provider)

    print("Recovery decision:", decision)

    error_queue.task_done()
    worker.join(timeout=3)

    assert decision == "fallback_to_deepgram"
    assert not worker.is_alive()

    print("STT ERROR INTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
