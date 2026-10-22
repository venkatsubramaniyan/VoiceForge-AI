import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "common_voice"
    / "evaluation_subset"
    / "manifest.json"
)


def main():
    samples = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    converted = 0
    skipped = 0

    for sample in samples:
        mp3_path = PROJECT_ROOT / sample["audio_path"]
        wav_path = mp3_path.with_suffix(".wav")

        if not mp3_path.is_file():
            raise FileNotFoundError(mp3_path)

        if wav_path.is_file():
            skipped += 1
            continue

        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-n",
                "-i",
                str(mp3_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
        )

        converted += 1
        print(f"Converted: {wav_path.name}")

    print(f"\nTotal samples: {len(samples)}")
    print(f"Converted: {converted}")
    print(f"Already converted: {skipped}")


if __name__ == "__main__":
    main()