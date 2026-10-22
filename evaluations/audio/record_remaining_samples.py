
import wave
from pathlib import Path

import sounddevice as sd


SAMPLE_RATE = 16000
CHANNELS = 1
DURATION_SECONDS = 6

OUTPUT_DIR = Path(__file__).resolve().parent

SAMPLES = [
    {
        "id": "utt_002",
        "text": "I want to cancel order A B five six seven eight",
        "style": "Speak slightly faster than normal",
    },
    {
        "id": "utt_003",
        "text": "Compare orders A B one two three four and A B five six seven eight",
        "style": "Speak normally with mild background noise",
    },
]


def record_sample(sample: dict) -> None:
    print(f"\nRecording: {sample['id']}")
    print(f"Say: {sample['text']}")
    print(f"Instruction: {sample['style']}")

    input("\nPress Enter when ready to record...")

    print("Recording started!")

    audio = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )

    sd.wait()

    output_path = OUTPUT_DIR / f"{sample['id']}.wav"

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio.tobytes())

    print(f"Saved: {output_path}")


def main() -> None:
    for sample in SAMPLES:
        record_sample(sample)

    print("\nBoth recordings completed!")


if __name__ == "__main__":
    main()
