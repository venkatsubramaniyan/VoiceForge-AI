
import re


def normalize_entity(value: str) -> str:
    return value.strip().upper()


def evaluate_entity(
    expected_entity: str,
    hypothesis: str,
) -> bool:
    expected = normalize_entity(expected_entity)

    # Find the annotated entity as a complete identifier.
    pattern = rf"(?<!\w){re.escape(expected)}(?!\w)"

    match = re.search(pattern, hypothesis.upper())

    return match is not None


if __name__ == "__main__":
    sample = {
        "reference": "Track my order AB-1234",
        "hypothesis": "Please track order ab-1234",
        "expected_entities": {
            "order_id": "AB-1234",
        },
    }

    expected_order_id = sample["expected_entities"]["order_id"]

    correct = evaluate_entity(
        expected_entity=expected_order_id,
        hypothesis=sample["hypothesis"],
    )

    print("Reference:", sample["reference"])
    print("Hypothesis:", sample["hypothesis"])
    print("Expected order ID:", expected_order_id)
    print("Entity correctly recognized:", correct)
    print(f"Entity accuracy: {100.0 if correct else 0.0:.2f}%")
