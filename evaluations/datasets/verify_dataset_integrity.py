
import argparse
import json
import wave
from collections import Counter
from pathlib import Path


def verify_dataset(dataset_path: Path) -> bool:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) else data

    errors = []
    sample_ids = set()
    audio_paths = set()

    for sample in samples:
        sample_id = sample.get("id")
        audio_value = sample.get("audio_path")
        reference = sample.get("reference")

        if not sample_id or sample_id in sample_ids:
            errors.append(f"Missing or duplicate sample ID: {sample_id}")
        sample_ids.add(sample_id)

        if not audio_value:
            errors.append(f"{sample_id}: Missing audio path")
            continue

        audio_path = Path(audio_value)

        if str(audio_path) in audio_paths:
            errors.append(f"{sample_id}: Duplicate audio path")
        audio_paths.add(str(audio_path))

        if not isinstance(reference, str) or not reference.strip():
            errors.append(f"{sample_id}: Empty reference transcript")

        if not audio_path.is_file():
            errors.append(f"{sample_id}: Audio file not found: {audio_path}")
            continue

        try:
            with wave.open(str(audio_path), "rb") as wav:
                if wav.getframerate() != 16000:
                    errors.append(f"{sample_id}: Invalid sample rate")
                if wav.getnchannels() != 1:
                    errors.append(f"{sample_id}: Audio is not mono")
                if wav.getsampwidth() != 2:
                    errors.append(f"{sample_id}: Audio is not 16-bit")
                if wav.getcomptype() != "NONE":
                    errors.append(f"{sample_id}: Audio is compressed")
        except Exception as exc:
            errors.append(f"{sample_id}: WAV validation failed: {exc}")

    print("\n=== Dataset Integrity Verification ===")
    print(f"Total samples: {len(samples)}")
    print(f"Unique sample IDs: {len(sample_ids)}")
    print(f"Unique audio files: {len(audio_paths)}")
    print(f"Validation errors: {len(errors)}")

    for error in errors:
        print("ERROR:", error)

    print("\n=== Dataset Metadata Assessment ===")

    for field in ("accent", "noise", "speaking_style"):
        counts = Counter(
            str(sample.get(field, "missing"))
            for sample in samples
        )

        print(f"\n{field.upper()}")

        for label, count in counts.items():
            print(f"  {label}: {count}")

        usable = [
            label
            for label in counts
            if label.lower() not in ("unknown", "missing", "none", "")
        ]

        if len(usable) >= 2:
            print("  Slice comparison: POSSIBLE")
        else:
            print("  Slice comparison: NOT SUPPORTED")

    passed = not errors

    print("\nDataset integrity:", "PASSED" if passed else "FAILED")
    return passed


def main():
    parser = argparse.ArgumentParser(
        description="Verify STT evaluation dataset integrity."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the evaluation dataset JSON file.",
    )
    args = parser.parse_args()

    if not verify_dataset(Path(args.dataset)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
