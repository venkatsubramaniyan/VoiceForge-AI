
import os

from deepgram import DeepgramClient
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv("DEEPGRAM_API_KEY")

if not api_key:
    raise ValueError("DEEPGRAM_API_KEY is missing from .env")

client = DeepgramClient(api_key=api_key)

with open("speech_test.wav", "rb") as audio_file:
    audio_data = audio_file.read()

print("Audio file size:", len(audio_data), "bytes")

response = client.listen.v1.media.transcribe_file(
    request=audio_data,
    model="nova-3",
    language="en",
    smart_format=True
)

print("\nFULL DEEPGRAM RESPONSE:")
print(response.model_dump_json(indent=2))
