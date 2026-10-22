
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


errors = []


def handle_transcription(result):
    if result.is_final:
        print("FINAL:", result.text)


def handle_error(message):
    errors.append(message)
    print("APPLICATION ERROR:", message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

started = adapter.start()

if started:
    try:
        input("Speak briefly, then press Enter to stop...\n")
    except KeyboardInterrupt:
        print("\nStop requested.")
    finally:
        print("Calling stop() for the first time...")
        adapter.stop()

        print("Calling stop() for the second time...")
        adapter.stop()

    print("Final adapter state:", adapter.state)
    print("Running:", adapter.running)
    print("Number of application errors:", len(errors))

    assert adapter.state == "idle"
    assert adapter.running is False
    assert len(errors) == 0

    print("Active-session double-stop test PASSED")
else:
    print("Recognition could not start.")
