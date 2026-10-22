
import os

from dotenv import load_dotenv
from voiceforge.stt.azure_adapter import AzureSTTAdapter
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


def handle_transcription(result):
    if result.is_final:
        print(f"[{result.provider}] FINAL: {result.text}")
    else:
        print(f"[{result.provider}] PARTIAL: {result.text}")


def handle_error(error_message):
    print("STT ERROR:", error_message)


def create_stt_adapter(provider):
    if provider == "azure":
        return AzureSTTAdapter(
            on_transcription=handle_transcription,
            on_error=handle_error
        )

    if provider == "deepgram":
        return DeepgramSTTAdapter(
            on_transcription=handle_transcription,
            on_error=handle_error
        )

    raise ValueError(f"Unsupported STT provider: {provider}")


def main():
    load_dotenv()

    provider = os.getenv("STT_PROVIDER", "azure").strip().lower()

    adapter = create_stt_adapter(provider)

    print("Selected STT provider:", provider)

    try:
        started = adapter.start()

        if started is False:
            print("STT adapter could not start.")
            return

        try:
            input("Speak now. Press Enter to stop...\n")
        except KeyboardInterrupt:
            print("\nStop requested by user.")

    finally:
        adapter.stop()


if __name__ == "__main__":
    main()
