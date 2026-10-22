
import wave
from pathlib import Path


AUDIO_PATH = Path(__file__).resolve().parent / "utt_001.wav"


def validate_audio() -> None:
    with wave.open(str(AUDIO_PATH), "rb") as audio:
        sample_rate = audio.getframerate()
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        frames = audio.getnframes()

    duration = frames / sample_rate

    print("Sample rate:", sample_rate, "Hz")
    print("Channels:", channels)
    print("Bit depth:", sample_width * 8)
    print(f"Duration: {duration:.2f} seconds")

    assert sample_rate == 16000
    assert channels == 1
    assert sample_width == 2
    assert frames > 0

    print("Audio validation passed!")


if __name__ == "__main__":
    validate_audio()
