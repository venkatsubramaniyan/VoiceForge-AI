
import re


def extract_order_id(transcript: str) -> str | None:
    pattern = r"\b[A-Za-z]{2}-\d{4}\b"
    match = re.search(pattern, transcript)

    if match is None:
        return None

    return match.group(0).upper()


def evaluate_order_id(
    reference: str,
    hypothesis: str,
) -> None:
    expected = extract_order_id(reference)
    predicted = extract_order_id(hypothesis)

    if expected is None:
        print("No reference order ID found.")
        return

    correct = expected == predicted

    print("Expected order ID:", expected)
    print("Predicted order ID:", predicted)
    print("Entity match:", correct)
    print(f"Entity accuracy: {100.0 if correct else 0.0:.2f}%")


if __name__ == "__main__":
    evaluate_order_id(
        reference="Track my order AB-1234",
        hypothesis="Track my order AB-1235",
    )
