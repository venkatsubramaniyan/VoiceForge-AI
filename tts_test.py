
import os
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

speech_config = speechsdk.SpeechConfig(
    subscription=os.getenv("AZURE_SPEECH_KEY"),
    region=os.getenv("AZURE_SPEECH_REGION")
)

speech_config.speech_synthesis_voice_name = "en-IN-NeerjaNeural"

audio_config = speechsdk.audio.AudioOutputConfig(
    use_default_speaker=True
)

synthesizer = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=audio_config
)

text = "Hello! I am VoiceForge AI. How can I help you today?"

print("Generating speech...")

result = synthesizer.speak_text_async(text).get()

if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
    print("Speech generated successfully.")
elif result.reason == speechsdk.ResultReason.Canceled:
    cancellation = speechsdk.SpeechSynthesisCancellationDetails(result)
    print("Synthesis canceled:", cancellation.reason)
    print("Error details:", cancellation.error_details)
