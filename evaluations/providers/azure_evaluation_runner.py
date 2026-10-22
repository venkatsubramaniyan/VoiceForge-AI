
import json
import os
import re
import sys
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from jiwer import cer, wer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluations.metrics.order_id_normalization import normalize_order_id


load_dotenv(PROJECT_ROOT / ".env")

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluations"
    / "datasets"
    / "stt_evaluation_dataset.json"
)

SAMPLE_ID = sys.argv[1] if len(sys.argv) > 1 else "utt_001"


def normalize_transcript(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def transcribe_with_azure(audio_path: Path) -> str:
    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise ValueError("Missing Azure Speech credentials in .env")

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key,
        region=speech_region,
    )
    speech_config.speech_recognition_language = "en-IN"

    audio_config = speechsdk.audio.AudioConfig(
        filename=str(audio_path)
    )

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    result = recognizer.recognize_once_async().get()

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        return result.text

    if result.reason == speechsdk.ResultReason.Canceled:
        details = speechsdk.CancellationDetails(result)
        raise RuntimeError(
            f"Azure recognition canceled: {details.error_details}"
        )

    raise RuntimeError(
        f"Azure recognition failed: {result.reason}"
    )


def extract_order_ids(transcript: str) -> set[str]:
    pattern = r"\b[A-Za-z]{2}[-\s]?\d{4}\b"

    matches = re.findall(
        pattern,
        transcript,
        flags=re.IGNORECASE,
    )

    return {normalize_order_id(match) for match in matches}


def evaluate_sample(sample: dict) -> None:
    audio_path = PROJECT_ROOT / sample["audio_path"]

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    reference = sample["reference"]

    print(f"Evaluating: {sample['id']}")
    print("Calling Azure STT...")

    hypothesis = transcribe_with_azure(audio_path)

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
        for value in sample["expected_entities"]["order_id"]
    }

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

    exact_entity_match = expected == predicted

    print("\n--- Azure STT Evaluation ---")
    print("Reference:", reference)
    print("Azure transcript:", hypothesis)

    print(f"\nWER: {word_error_rate:.2%}")
    print(f"CER: {character_error_rate:.2%}")

    print("\nExpected entities:", sorted(expected))
    print("Predicted entities:", sorted(predicted))

    print(f"Entity precision: {precision:.2%}")
    print(f"Entity recall: {recall:.2%}")
    print(f"Entity F1: {f1:.2%}")
    print("Exact entity match:", exact_entity_match)


def main() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    sample = next(
        (item for item in dataset if item["id"] == SAMPLE_ID),
        None,
    )

    if sample is None:
        raise ValueError(f"Sample not found: {SAMPLE_ID}")

    evaluate_sample(sample)


if __name__ == "__main__":
    main()
