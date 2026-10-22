
import os

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv

from voiceforge.stt.models import TranscriptionResult
from voiceforge.stt.interface import STTInterface


class AzureSTTAdapter(STTInterface):

    def __init__(self, on_transcription, on_error):
        load_dotenv()

        self.on_transcription = on_transcription
        self.on_error = on_error

        speech_config = speechsdk.SpeechConfig(
            subscription=os.getenv("AZURE_SPEECH_KEY"),
            region=os.getenv("AZURE_SPEECH_REGION")
        )

        speech_config.speech_recognition_language = "en-IN"

        audio_config = speechsdk.audio.AudioConfig(
            use_default_microphone=True
        )

        self.recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config
        )

        self.recognizer.recognizing.connect(self.on_recognizing)
        self.recognizer.recognized.connect(self.on_recognized)
        self.recognizer.canceled.connect(self.on_canceled)
        self.recognizer.session_stopped.connect(self.on_session_stopped)

    def on_recognizing(self, event):
        """Handle partial transcription."""

        if event.result.text.strip():
            transcription = TranscriptionResult(
                text=event.result.text,
                is_final=False,
                provider="azure"
            )

            self.on_transcription(transcription)

    def on_recognized(self, event):
        """Handle final transcription."""

        result = event.result

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            if result.text.strip():
                transcription = TranscriptionResult(
                    text=result.text,
                    is_final=True,
                    provider="azure"
                )

                self.on_transcription(transcription)

        elif result.reason == speechsdk.ResultReason.NoMatch:
            print("No recognizable speech in this segment")

    def on_canceled(self, event):
        """Handle recognition cancellation."""

        print("EVENT: Recognition canceled")

        details = event.result.cancellation_details
        print("Cancellation reason:", details.reason)

        if details.reason == speechsdk.CancellationReason.Error:
            self.on_error(details.error_details)

    def on_session_stopped(self, event):
        """Handle recognition session ending."""

        print("EVENT: Recognition session stopped")

    def start(self):
        """Start continuous recognition."""

        self.recognizer.start_continuous_recognition_async().get()
        print("Azure STT recognition started.")

    def stop(self):
        """Stop continuous recognition."""

        self.recognizer.stop_continuous_recognition_async().get()
        print("Azure STT recognition stopped.")
