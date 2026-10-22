
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluations.metrics.order_id_normalization import normalize_order_id


DATASET_PATH = (
    PROJECT_ROOT / "evaluations" / "datasets"
    / "stt_evaluation_dataset.json"
)


def evaluate_azure_entity() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    sample = next(
        item for item in dataset if item["id"] == "utt_001"
    )

    expected = sample["expected_entities"]["order_id"][0]

    # Actual Azure result from our first recording
    azure_transcript = "Please track my order AB1234."

    # Extract the identifier following "order"
    import re

    match = re.search(
        r"\border\s+([A-Za-z]{2}[-\s]?\d{4})\b",
        azure_transcript,
        flags=re.IGNORECASE,
    )

    predicted = match.group(1) if match else None

    correct = (
        normalize_order_id(expected) == normalize_order_id(predicted)
        if predicted
        else False
    )

    print("Ground truth:", expected)
    print("Azure transcript:", azure_transcript)
    print("Extracted entity:", predicted)
    print("Entity match:", correct)
    print(f"Entity accuracy: {100.0 if correct else 0.0:.2f}%")


if __name__ == "__main__":
    evaluate_azure_entity()
