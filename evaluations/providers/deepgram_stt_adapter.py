
import os
from pathlib import Path

from deepgram import DeepgramClient
from dotenv import load_dotenv


load_dotenv()


class DeepgramSTTAdapter:
    def __init__(self):
        api_key = os.getenv("DEEPGRAM_API_KEY")

        if not api_key:
            raise ValueError(
                "DEEPGRAM_API_KEY must be configured in .env"
            )

        self.client = DeepgramClient(api_key=api_key)

    def transcribe(self, audio_path: str) -> str:
        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {path}"
            )

        response = self.client.listen.v1.media.transcribe_file(
            request=path.read_bytes(),
            model="nova-3",
            language="en",
            smart_format=True,
        )

        channels = response.results.channels

        if not channels or not channels[0].alternatives:
            raise RuntimeError(
                f"Deepgram returned no transcript for: {path}"
            )

        transcript = (
            channels[0].alternatives[0].transcript.strip()
        )

        if not transcript:
            raise RuntimeError(
                f"Deepgram returned an empty transcript for: {path}"
            )

        return transcript
