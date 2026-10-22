
import queue
import threading
from unittest.mock import MagicMock

from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


errors = []


def handle_transcription(result):
    print("TRANSCRIPTION:", result.text)


def handle_error(message):
    errors.append(message)
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

adapter.running = True
adapter.state = "running"

sent_count = 0


def fake_send_media(chunk):
    global sent_count

    sent_count += 1

    if sent_count == 4:
        raise ConnectionError(
            "Simulated WebSocket failure on chunk 4"
        )


adapter.connection = MagicMock()
adapter.connection.send_media.side_effect = fake_send_media

# Add five audio chunks.
for number in range(5):
    adapter.audio_queue.put(
        f"audio-chunk-{number + 1}".encode()
    )

# Run the sender in a real thread.
sender = threading.Thread(
    target=adapter.send_audio
)
sender.start()
sender.join(timeout=3)

print("Sender finished:", adapter.sender_finished.is_set())
print(
    "Audio drain successful:",
    adapter.audio_drain_successful.is_set()
)
print("Chunks attempted:", sent_count)
print("Chunks remaining:", adapter.audio_queue.qsize())

assert not sender.is_alive()
assert adapter.sender_finished.is_set()
assert not adapter.audio_drain_successful.is_set()
assert adapter.failure_reported is True
assert sent_count == 4
assert adapter.audio_queue.qsize() == 1
assert any(
    "Simulated WebSocket failure" in error
    for error in errors
)

print("AUDIO TRANSMISSION FAILURE TEST PASSED")
