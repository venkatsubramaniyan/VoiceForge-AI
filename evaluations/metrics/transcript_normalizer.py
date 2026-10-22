
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedTranscript:
    original: str
    normalized: str


def normalize_transcript(text: str) -> NormalizedTranscript:
    normalized = text.lower()

    # Preserve hyphens inside identifiers and words.
    # Replace other punctuation with spaces.
    normalized = re.sub(r"[^\w\s-]", " ", normalized)

    # Standardize whitespace.
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return NormalizedTranscript(
        original=text,
        normalized=normalized,
    )


if __name__ == "__main__":
    examples = [
        "Order 4874.",
        "Track order AB-1234!",
        "Track/order 4874",
    ]

    for example in examples:
        result = normalize_transcript(example)
        print("Original:", result.original)
        print("Normalized:", result.normalized)
        print()
