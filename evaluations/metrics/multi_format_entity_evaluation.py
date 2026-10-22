
import re


ORDER_ID_PATTERNS = [
    r"\b[A-Za-z]{2}-\d{4}\b",
    r"\bORD-\d{5}\b",
    r"\b\d{4}\b",
]


def extract_order_id(transcript: str) -> str | None:
    for pattern in ORDER_ID_PATTERNS:
        match = re.search(pattern, transcript, flags=re.IGNORECASE)

        if match:
            return match.group(0).upper()

    return None


def evaluate_order_id(reference: str, hypothesis: str) -> None:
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
    print()


if __name__ == "__main__":
    examples = [
        ("Track order AB-1234", "Track order AB-1234"),
        ("Track order 4874", "Track order 4875"),
        ("Track order ORD-98765", "Track order ORD-98765"),
    ]

    for reference, hypothesis in examples:
        evaluate_order_id(reference, hypothesis)
