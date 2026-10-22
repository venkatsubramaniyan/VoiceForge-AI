
import json
from pathlib import Path


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "stt_evaluation_dataset.json"
)

REQUIRED_FIELDS = {
    "id",
    "audio_path",
    "reference",
    "expected_entities",
    "accent",
    "noise",
    "speaking_style",
}


def validate_dataset() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a list.")

    seen_ids = set()

    for index, sample in enumerate(dataset, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} must be an object.")

        missing = REQUIRED_FIELDS - sample.keys()

        if missing:
            raise ValueError(
                f"Sample {index} missing fields: {sorted(missing)}"
            )

        if sample["id"] in seen_ids:
            raise ValueError(f"Duplicate ID: {sample['id']}")

        seen_ids.add(sample["id"])

        if not isinstance(sample["reference"], str):
            raise ValueError(
                f"Invalid reference in sample {sample['id']}"
            )

        if not isinstance(sample["expected_entities"], dict):
            raise ValueError(
                f"Invalid entities in sample {sample['id']}"
            )

        print(f"Validated: {sample['id']}")

    print(f"\nDataset validation passed: {len(dataset)} samples")


if __name__ == "__main__":
    validate_dataset()
