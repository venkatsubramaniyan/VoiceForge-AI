
import re


ORDER_ID_PATTERN = r"\b[A-Za-z]{2}-\d{4}\b"


def extract_order_ids(transcript: str) -> set[str]:
    matches = re.findall(
        ORDER_ID_PATTERN,
        transcript,
        flags=re.IGNORECASE,
    )
    return {match.upper() for match in matches}


def evaluate_entities(
    expected_entities: list[str],
    hypothesis: str,
) -> None:
    expected = {entity.upper() for entity in expected_entities}
    predicted = extract_order_ids(hypothesis)

    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    print("Expected:", expected)
    print("Predicted:", predicted)
    print("TP:", tp, "FP:", fp, "FN:", fn)
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1: {f1:.2%}")


if __name__ == "__main__":
    sample = {
        "expected_entities": ["AB-1234", "AB-5678"],
        "hypothesis": "Track order AB-1234 or AB-9999",
    }

    evaluate_entities(
        sample["expected_entities"],
        sample["hypothesis"],
    )
