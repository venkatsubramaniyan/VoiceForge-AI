
import os
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv


load_dotenv()


class AzureSTTAdapter:
    def __init__(self):
        speech_key = os.getenv("AZURE_SPEECH_KEY")
        speech_region = os.getenv("AZURE_SPEECH_REGION")

        if not speech_key or not speech_region:
            raise ValueError(
                "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION "
                "must be configured in .env"
            )

        self.speech_config = speechsdk.SpeechConfig(
            subscription=speech_key,
            region=speech_region,
        )

        self.speech_config.speech_recognition_language = "en-US"

    def transcribe(self, audio_path: str) -> str:
        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {path}"
            )

        audio_config = speechsdk.audio.AudioConfig(
            filename=str(path)
        )

        recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config,
            audio_config=audio_config,
        )

        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text.strip()

        if result.reason == speechsdk.ResultReason.NoMatch:
            raise RuntimeError(
                f"Azure STT could not recognize speech: {path}"
            )

        if result.reason == speechsdk.ResultReason.Canceled:
            cancellation = result.cancellation_details
            raise RuntimeError(
                f"Azure STT canceled: {cancellation.reason} "
                f"- {cancellation.error_details}"
            )

        raise RuntimeError(
            f"Unexpected Azure STT result: {result.reason}"
        )
