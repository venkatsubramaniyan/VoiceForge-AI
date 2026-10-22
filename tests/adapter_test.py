
from voiceforge.stt.azure_adapter import AzureSTTAdapter


def handle_transcription(transcription):
    if transcription.is_final:
        print("APPLICATION FINAL:", transcription.text)
    else:
        print("APPLICATION PARTIAL:", transcription.text)


def handle_error(error_message):
    print("APPLICATION ERROR:", error_message)


adapter = AzureSTTAdapter(
    on_transcription=handle_transcription,
    on_error=handle_error
)

adapter.start()

try:
    input("Speak now. Press Enter to stop...\n")
finally:
    adapter.stop()
