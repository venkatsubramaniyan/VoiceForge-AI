
import time
from unittest.mock import MagicMock

from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


errors = []


def handle_transcription(result):
    print("APPLICATION TRANSCRIPTION:", result.text)


def handle_error(message):
    errors.append(message)
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

# Simulate an active session.
adapter.state = "running"
adapter.running = True

# Simulate successful completion of the audio sender.
adapter.sender_finished.set()

# Keep independent references for assertions after cleanup.
fake_connection = MagicMock()
fake_context = MagicMock()

adapter.connection = fake_connection
adapter.connection_context = fake_context

adapter.microphone = None
adapter.sender_thread = None
adapter.listener_thread = None

print("TEST: Deepgram never returns final transcription")

start_time = time.perf_counter()

adapter.stop()

elapsed = time.perf_counter() - start_time

print(f"Shutdown duration: {elapsed:.2f} seconds")
print("Final adapter state:", adapter.state)

# Verify finalization and closure were requested.
fake_connection.send_finalize.assert_called_once()
fake_connection.send_close_stream.assert_called_once()
fake_context.__exit__.assert_called_once_with(
    None, None, None
)

# Verify bounded shutdown.
assert 3 <= elapsed < 5

# Verify lifecycle cleanup.
assert adapter.state == "idle"
assert adapter.running is False
assert adapter.connection is None
assert adapter.connection_context is None

# No unexpected application errors should occur.
assert errors == [], f"Unexpected errors: {errors}"

print("ADAPTER SHUTDOWN TIMEOUT TEST PASSED")
