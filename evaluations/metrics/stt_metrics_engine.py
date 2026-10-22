
import re

from jiwer import cer, wer

from evaluations.metrics.order_id_normalization import normalize_order_id


ORDER_ID_PATTERN = r"\b[A-Za-z]{2}[-\s]?\d{4}\b"

NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

NUMBER_WORD_PATTERN = (
    r"\b(?:zero|one|two|three|four|five|six|"
    r"seven|eight|nine|ten)\b"
)


def normalize_number_words(text: str) -> str:
    # Convert standalone number words into digits.
    # Example: "four" -> "4"
    # Words inside other words remain unchanged.
    return re.sub(
        NUMBER_WORD_PATTERN,
        lambda match: NUMBER_WORDS[match.group().lower()],
        text,
        flags=re.IGNORECASE,
    )


def normalize_transcript(text: str) -> str:
    # Standardize valid order ID formatting before
    # calculating WER and CER.
    text = re.sub(
        ORDER_ID_PATTERN,
        lambda match: normalize_order_id(match.group()),
        text,
        flags=re.IGNORECASE,
    )

    # Normalize standalone number words.
    text = normalize_number_words(text)

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_order_ids(transcript: str) -> set[str]:
    matches = re.findall(
        ORDER_ID_PATTERN,
        transcript,
        flags=re.IGNORECASE,
    )

    return {
        normalize_order_id(match)
        for match in matches
    }


def evaluate_transcript(
    reference: str,
    hypothesis: str,
    expected_entities: dict,
) -> dict:

    normalized_reference = normalize_transcript(reference)
    normalized_hypothesis = normalize_transcript(hypothesis)

    word_error_rate = wer(
        normalized_reference,
        normalized_hypothesis,
    )

    character_error_rate = cer(
        normalized_reference,
        normalized_hypothesis,
    )

    expected = {
        normalize_order_id(value)
        for value in expected_entities.get("order_id", [])
    }

    predicted = extract_order_ids(hypothesis)

    true_positives = len(expected & predicted)
    false_positives = len(predicted - expected)
    false_negatives = len(expected - predicted)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "reference": reference,
        "hypothesis": hypothesis,
        "wer": word_error_rate,
        "cer": character_error_rate,
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "entity_exact_match": expected == predicted,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "expected_entities": sorted(expected),
        "predicted_entities": sorted(predicted),
    }
