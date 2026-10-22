
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


errors = []


def handle_transcription(result):
    pass


def handle_error(message):
    errors.append(message)
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

print("Initial state:", adapter.state)

adapter.stop()
print("State after first stop:", adapter.state)

adapter.stop()
print("State after second stop:", adapter.state)

assert adapter.state == "idle"
assert adapter.running is False
assert len(errors) == 0

print("Repeated-stop test PASSED")
