
import os
import time

from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk
from voiceforge.stt.models import TranscriptionResult

load_dotenv()

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    #subscription="invalid-key-for-testing",
    region=os.getenv("AZURE_SPEECH_REGION")
)

speech_config.speech_recognition_language = "en-IN"

audio_config = speechsdk.audio.AudioConfig(
    use_default_microphone=True
)

recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config,
    audio_config=audio_config
)


def on_recognizing(event):
    if event.result.text.strip():
        transcription = TranscriptionResult(
            text=event.result.text,
            is_final=False,
            provider="azure"
        )

        print("PARTIAL:", transcription)


def on_recognized(event):
    result = event.result

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        if result.text.strip():
            transcription = TranscriptionResult(
                text=result.text,
                is_final=True,
                provider="azure"
            )

            print("FINAL:", transcription)

    elif result.reason == speechsdk.ResultReason.NoMatch:
        print("No recognizable speech in this segment")

recognizer.recognizing.connect(on_recognizing)
recognizer.recognized.connect(on_recognized)
def on_session_stopped(event):
    print("EVENT: Azure recognition session stopped")


recognizer.session_stopped.connect(on_session_stopped)

def on_canceled(event):
    print("EVENT: Recognition canceled")

    try:
        details = event.result.cancellation_details

        print("Reason:", details.reason)
        print("Error details:", details.error_details)

    except Exception as error:
        print("Callback exception:", type(error).__name__)
        print("Exception message:", str(error))

recognizer.canceled.connect(on_canceled)

print("Listening continuously. Please speak...")

recognizer.start_continuous_recognition_async().get()

try:
    input("Press Enter to stop recognition...\n")
finally:
    recognizer.stop_continuous_recognition_async().get()

print("Recognition stopped.")
