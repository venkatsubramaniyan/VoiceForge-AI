
import queue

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

# Replace the normal queue with a tiny queue.
adapter.audio_queue = queue.Queue(maxsize=2)

# Simulate two microphone chunks.
adapter.microphone_callback(
    b"chunk-1", 1600, None, None
)
adapter.microphone_callback(
    b"chunk-2", 1600, None, None
)

print("Queue size before overflow:", adapter.audio_queue.qsize())

# Third chunk exceeds the queue capacity.
adapter.microphone_callback(
    b"chunk-3", 1600, None, None
)

print("Failure reported:", adapter.failure_reported)
print("Adapter state:", adapter.state)
print("Audio drain successful:",
      adapter.audio_drain_successful.is_set())

assert adapter.audio_queue.qsize() == 2
assert adapter.failure_reported is True
assert adapter.running is False
assert adapter.state == "failed"
assert not adapter.audio_drain_successful.is_set()

assert len(errors) == 1
assert "queue overflow" in errors[0]

print("MICROPHONE QUEUE OVERFLOW TEST PASSED")
