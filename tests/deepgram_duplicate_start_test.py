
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

# Simulate an adapter that is already running.
adapter.state = "running"
adapter.running = True

# Attempt to start it again.
started = adapter.start()

print("Second start succeeded:", started)
print("Adapter state:", adapter.state)
print("Number of errors:", len(errors))

assert started is False
assert adapter.state == "running"
assert len(errors) == 1
assert adapter.microphone is None
assert adapter.connection is None

print("Duplicate-start protection test PASSED")
