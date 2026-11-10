import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from voiceforge.tts.text_preprocessor import Pronunciation, TextPreprocessor
from voiceforge.tts.text_segmenter import StreamingTextSegmenter


FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = json.loads((FIXTURES / "normalization.json").read_text(encoding="utf-8"))
DICTIONARY = {
    key: Pronunciation(**value)
    for key, value in json.loads(
        (FIXTURES / "pronunciations.json").read_text(encoding="utf-8"),
    ).items()
}


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case["text"])
def test_normalization_corpus(case):
    processor = TextPreprocessor(active=True, pronunciations=DICTIONARY)
    assert processor.normalize(case["text"]) == case["spoken"]


@pytest.mark.parametrize(
    ("order", "expected"),
    [("DMY", "three July two thousand twenty six"),
     ("MDY", "seven March two thousand twenty six"),
     ("preserve", "03/07/2026")],
)
def test_date_order_is_explicit(order, expected):
    assert TextPreprocessor(active=True, date_order=order).normalize("03/07/2026") == expected


def test_disabled_and_unsupported_locale():
    assert TextPreprocessor().normalize("₹1,250.50") == "₹1,250.50"
    with pytest.raises(ValueError, match="locale"):
        TextPreprocessor(locale="ta-IN")
    with pytest.raises(ValueError, match="Date order"):
        TextPreprocessor(date_order="guess")
    assert TextPreprocessor(active=True, locale="en-US").normalize("INR 1,25,000") == "INR 1,25,000"


def test_replacements_are_not_normalized_twice():
    processor = TextPreprocessor(
        active=True, pronunciations={"Srinivasan": Pronunciation("Ticket 001")},
    )
    assert processor.normalize("Srinivasan") == "Ticket 001"


def test_ssml_escapes_all_untrusted_text_and_attributes():
    processor = TextPreprocessor(
        active=True, pronunciations={"Name": Pronunciation("Naym", 'x" & < y')},
    )
    untrusted = '<audio src="https://invalid"/> & Name'
    document = processor.ssml(untrusted, 'en-IN-Voice"><evil/>')
    root = ElementTree.fromstring(document)
    ns = {"s": "http://www.w3.org/2001/10/synthesis"}
    assert root.find(".//s:audio", ns) is None
    assert root.find(".//s:evil", ns) is None
    phoneme = root.find(".//s:phoneme", ns)
    assert phoneme is not None and phoneme.attrib["ph"] == 'x" & < y'
    assert '<audio src="https://invalid"/>' in "".join(root.itertext())
    with pytest.raises(ValueError, match="invalid XML"):
        processor.ssml("\x00", "voice")


async def deltas(parts):
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_every_delta_split_preserves_identifiers_and_spans():
    value = "  Pay ₹1,250.50. policy number AB-00123. Namaste! "
    expected = None
    for cut in range(len(value) + 1):
        segments = [
            item async for item in StreamingTextSegmenter(160, 512).segment_spans(
                deltas([value[:cut], value[cut:]]),
            )
        ]
        result = [TextPreprocessor(active=True).normalize(item.text) for item in segments]
        if expected is None:
            expected = result
        assert result == expected
        for item in segments:
            assert value[item.start:item.end] == item.text
            assert not item.hard_split


@pytest.mark.asyncio
async def test_hard_split_tokens_are_flagged_for_no_normalization():
    value = "AB-0001234567890123456789"
    segments = [
        item async for item in StreamingTextSegmenter(8, 8).segment_spans(deltas([value]))
    ]
    assert "".join(item.text for item in segments) == value
    assert all(item.hard_split for item in segments)


def test_root_configuration_loads_dictionary_without_credentials(monkeypatch):
    import voiceforge.tts.text_preprocessor as module
    monkeypatch.setattr(module, "settings", lambda: {
        "VOICEFORGE_TTS_PRONUNCIATION_FILE": str(FIXTURES / "pronunciations.json"),
        "VOICEFORGE_TTS_NORMALIZATION_LOCALE": "en-IN",
        "VOICEFORGE_TTS_DATE_ORDER": "DMY",
    })
    monkeypatch.setattr(module, "enabled", lambda _name: True)
    assert module.TextPreprocessor.from_env().normalize("LIC") == "L I C"


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["policy number AB-" + "0" * 100, "USD " + "1" * 100])
async def test_protected_tokens_cannot_defeat_hard_buffer_limit(value):
    segments = [
        item async for item in StreamingTextSegmenter(8, 24).segment_spans(deltas([value]))
    ]
    assert max(len(item.text) for item in segments) <= 24
    assert segments[0].hard_split
    assert "".join(item.text for item in segments) == value


@pytest.mark.asyncio
async def test_multiword_name_and_currency_remain_whole_near_target():
    segmenter = StreamingTextSegmenter(
        12, 100, protected_phrases=("Srinivasan Rao",),
    )
    value = "Hello Srinivasan Rao paid USD 1,250.50 today."
    segments = [item async for item in segmenter.segment_spans(deltas(list(value)))]
    assert any("Srinivasan Rao" in item.text for item in segments)
    assert any("USD 1,250.50" in item.text for item in segments)
