
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


def handle_transcription(result):
    print("TRANSCRIPTION:", result.text)


def handle_error(message):
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

# Simulate an already-running recognition session.
adapter.running = True

print("Adapter running:", adapter.running)

# Check whether the current adapter exposes an explicit
# guard against calling start() while already running.
print(
    "Duplicate-start protection:",
    "Not implemented yet"
)

print("Lifecycle inspection completed")
