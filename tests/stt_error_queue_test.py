
import queue
import threading

error_queue = queue.Queue()


def on_stt_error(error_message):
    print("BACKGROUND: STT error reported")
    error_queue.put(error_message)


def simulate_provider_failure():
    on_stt_error("Azure STT connection failed")


def main():
    worker = threading.Thread(
        target=simulate_provider_failure
    )

    worker.start()

    error_message = error_queue.get(timeout=3)

    print("MAIN THREAD: Received:", error_message)

    error_queue.task_done()

    worker.join(timeout=3)

    assert error_message == "Azure STT connection failed"
    assert error_queue.empty()
    assert not worker.is_alive()

    print("STT ERROR QUEUE TEST PASSED")


if __name__ == "__main__":
    main()
