
import os
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

AUDIO_PATH = (
    PROJECT_ROOT / "evaluations" / "audio" / "utt_001.wav"
)


def transcribe_audio() -> None:
    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise ValueError(
            "Azure Speech credentials are missing from .env"
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key,
        region=speech_region,
    )

    speech_config.speech_recognition_language = "en-IN"

    audio_config = speechsdk.audio.AudioConfig(
        filename=str(AUDIO_PATH)
    )

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    result = recognizer.recognize_once_async().get()

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        print("Azure STT transcript:", result.text)

    elif result.reason == speechsdk.ResultReason.NoMatch:
        print("Azure STT could not recognize speech.")

    elif result.reason == speechsdk.ResultReason.Canceled:
        details = speechsdk.CancellationDetails(result)
        print("Azure STT canceled:", details.reason)
        print("Error details:", details.error_details)


if __name__ == "__main__":
    transcribe_audio()
