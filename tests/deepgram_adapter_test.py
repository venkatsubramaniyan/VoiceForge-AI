
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


def handle_transcription(transcription):
    if transcription.is_final:
        print("APPLICATION FINAL:", transcription.text)
    else:
        print("APPLICATION PARTIAL:", transcription.text)


def handle_error(error_message):
    print("APPLICATION ERROR:", error_message)


adapter = DeepgramSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

started = adapter.start()

if started:
    try:
        input("Speak now. Press Enter to stop...\n")
    except KeyboardInterrupt:
        print("\nStop requested by user.")
    finally:
        adapter.stop()
else:
    print("APPLICATION: Speech recognition could not start.")
