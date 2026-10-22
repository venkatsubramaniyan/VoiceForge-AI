
import wave
from pathlib import Path

import sounddevice as sd


SAMPLE_RATE = 16000
CHANNELS = 1
DURATION_SECONDS = 6

OUTPUT_PATH = Path(__file__).resolve().parent / "utt_001.wav"


def record_audio() -> None:
    print("Recording starts now. Speak clearly.")

    audio = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )

    sd.wait()

    with wave.open(str(OUTPUT_PATH), "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio.tobytes())

    print(f"Recording saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    record_audio()
