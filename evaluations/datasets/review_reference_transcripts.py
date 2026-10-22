
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Select recordings for manual transcript validation."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) else data

    if not 1 <= args.count <= len(samples):
        parser.error("Count must be between 1 and the dataset size.")

    selected = random.Random(args.seed).sample(samples, args.count)

    print("\n=== Manual Reference Transcript Review ===")

    for index, sample in enumerate(selected, start=1):
        audio_path = Path(sample["audio_path"]).resolve()

        print(f"\nRecording {index}")
        print(f"Sample ID: {sample['id']}")
        print(f"Audio: {audio_path}")
        print(f"Reference: {sample['reference']}")

    print("\nListen to each recording and compare it with its reference.")
    print("Record PASS if the spoken words match, otherwise FAIL.")


if __name__ == "__main__":
    main()
