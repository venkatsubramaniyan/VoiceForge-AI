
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

# Simulate a running recognition session.
adapter.running = True

# Simulate the application initiating shutdown.
adapter.stopping = True
adapter.running = False

# Simulate Deepgram emitting a connection-close event.
adapter.handle_close(None)

print("Running:", adapter.running)
print("Number of application errors:", len(errors))

assert adapter.running is False
assert len(errors) == 0

print("Normal shutdown handling test PASSED")
