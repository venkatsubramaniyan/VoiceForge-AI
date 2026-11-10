import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict

from voiceforge.tts.text_preprocessor import Pronunciation, TextPreprocessor


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = Path(__file__).with_name("corpus.v1.json")


class Sample(TypedDict):
    id: str
    text: str
    expected_normalized_text: str
    locale: str
    pronunciation_targets: list[str]
    provider_support: dict[str, str]
    scoring_notes: str
    cancel_after_first_pcm: bool


def load_corpus(path: Path = DEFAULT_CORPUS) -> tuple[dict, list[Sample], TextPreprocessor]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("synthetic_only") is not True:
        raise ValueError("A version-1 synthetic-only corpus is required")
    config = data["normalization"]
    dictionary = json.loads(
        (ROOT / config["pronunciation_file"]).read_text(encoding="utf-8"),
    )
    processor = TextPreprocessor(
        active=True, locale=config["locale"], date_order=config["date_order"],
        pronunciations={key: Pronunciation(**entry) for key, entry in dictionary.items()},
    )
    samples = data["samples"]
    ids: set[str] = set()
    for sample in samples:
        if not re.fullmatch(r"[a-z0-9-]+", sample["id"]) or sample["id"] in ids:
            raise ValueError("Sample IDs must be unique safe slugs")
        ids.add(sample["id"])
        if len(sample["text"]) > 4096:
            raise ValueError(f"Corpus sample too long: {sample['id']}")
        if processor.normalize(sample["text"]) != sample["expected_normalized_text"]:
            raise ValueError(f"Normalization expectation mismatch: {sample['id']}")
        if set(sample["provider_support"]) != {"azure", "openai"}:
            raise ValueError("Every sample needs support notes for both providers")
        sample.setdefault("cancel_after_first_pcm", False)
    if not samples:
        raise ValueError("Corpus must not be empty")
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["pronunciation_sha256"] = hashlib.sha256(
        (ROOT / config["pronunciation_file"]).read_bytes(),
    ).hexdigest()
    return data, samples, processor
