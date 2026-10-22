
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

# Simulate an already-running recognition session.
adapter.running = True

# Simulate a Deepgram runtime error event.
adapter.handle_error("Simulated WebSocket failure")

print("Running after failure:", adapter.running)

# Simulate a second error from the same failed connection.
adapter.handle_error("Second error")

print("Number of application errors:", len(errors))

assert adapter.running is False
assert len(errors) == 1

print("Runtime failure handling test PASSED")
