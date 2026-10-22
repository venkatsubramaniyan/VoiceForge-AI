
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FIELDS = {
    "id",
    "audio_path",
    "reference",
    "expected_entities",
    "accent",
    "noise",
    "speaking_style",
}


def load_dataset(dataset_path: str) -> list[dict]:
    path = Path(dataset_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        samples = json.load(file)

    if not isinstance(samples, list) or not samples:
        raise ValueError("Dataset must be a non-empty list.")

    seen_ids = set()

    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} must be an object.")

        missing = REQUIRED_FIELDS - sample.keys()

        if missing:
            raise ValueError(
                f"Sample {index}: missing fields {sorted(missing)}"
            )

        sample_id = sample["id"]

        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Sample {index}: invalid ID")

        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")

        seen_ids.add(sample_id)

        for field in (
            "audio_path",
            "reference",
            "accent",
            "noise",
            "speaking_style",
        ):
            if not isinstance(sample[field], str) or not sample[field].strip():
                raise ValueError(
                    f"Sample {sample_id}: invalid {field}"
                )

        entities = sample["expected_entities"]

        if not isinstance(entities, dict):
            raise ValueError(
                f"Sample {sample_id}: expected_entities must be an object"
            )

        for entity_type, values in entities.items():
            if not isinstance(entity_type, str) or not entity_type.strip():
                raise ValueError(
                    f"Sample {sample_id}: invalid entity type"
                )

            if not isinstance(values, list) or not all(
                isinstance(value, str) and value.strip()
                for value in values
            ):
                raise ValueError(
                    f"Sample {sample_id}: invalid entities for {entity_type}"
                )

        audio_path = Path(sample["audio_path"])

        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Sample {sample_id}: audio not found: {audio_path}"
            )

    return samples
