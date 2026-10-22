
import wave
from pathlib import Path

import sounddevice as sd

SAMPLE_RATE = 16000
DURATION_SECONDS = 8

OUTPUT_PATH = Path(__file__).resolve().parent / "utt_003.wav"

print("Say: Compare orders A B one two three four and A B five six seven eight")
print("Speaking style: Normal, with mild background noise")

input("Press Enter when ready...")

print("Recording started!")

audio = sd.rec(
    int(SAMPLE_RATE * DURATION_SECONDS),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="int16",
)

sd.wait()

with wave.open(str(OUTPUT_PATH), "wb") as wav_file:
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(SAMPLE_RATE)
    wav_file.writeframes(audio.tobytes())

print(f"Recording saved: {OUTPUT_PATH}")
