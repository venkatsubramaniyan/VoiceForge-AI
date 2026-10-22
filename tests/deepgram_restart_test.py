
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


def handle_transcription(result):
    if result.is_final:
        print("FINAL:", result.text)


def handle_error(message):
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

for session_number in (1, 2):
    print(f"\nStarting session {session_number}...")

    started = adapter.start()

    if not started:
        print("Session failed to start.")
        break

    try:
        input(
            f"Session {session_number}: Speak, then press Enter to stop...\n"
        )
    except KeyboardInterrupt:
        print("\nStop requested.")
    finally:
        adapter.stop()

    print("State after stopping:", adapter.state)

    assert adapter.state == "idle"
    assert adapter.running is False

print("\nRestart test completed.")
