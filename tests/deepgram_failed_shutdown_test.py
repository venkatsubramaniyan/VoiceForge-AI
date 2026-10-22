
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

fake_connection = MagicMock()
fake_context = MagicMock()

adapter.connection = fake_connection
adapter.connection_context = fake_context

# Simulate a running session whose sender failed.
adapter.state = "running"
adapter.running = True
adapter.sender_finished.set()
adapter.failure_reported = True

# Crucially, audio_drain_successful remains unset.

print("TEST: Shutdown after incomplete audio delivery")

adapter.stop()

# Deepgram must NOT be asked to finalize incomplete audio.
fake_connection.send_finalize.assert_not_called()

# Cleanup must still happen.
fake_connection.send_close_stream.assert_called_once()
fake_context.__exit__.assert_called_once_with(
    None, None, None
)

assert adapter.audio_drain_successful.is_set() is False
assert adapter.state == "idle"
assert adapter.connection is None
assert adapter.connection_context is None

print("FINALIZATION BLOCKED AFTER AUDIO FAILURE: PASSED")
