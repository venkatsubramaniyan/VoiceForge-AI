import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


logger = logging.getLogger(__name__)
_TARGET_SETTING = "VOICEFORGE_TTS_TEXT_SEGMENT_TARGET_CHARS"
_MAX_SETTING = "VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS"
DEFAULT_TARGET_CHARS = 160
DEFAULT_MAX_BUFFER_CHARS = 512
_CLOSERS = "\"')]}\u201d\u2019"
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
    "vs", "etc", "e.g", "i.e", "a.m", "p.m",
})
_WORD_BEFORE_PERIOD = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*)\.$")
_PROTECTED_PHRASE = re.compile(
    r"(?<!\w)(?:(?:INR|USD|GBP|EUR|Rs\.?|[\u20b9$\u00a3\u20ac])\s*\d*[\d,.]*"
    r"|(?:policy|account|ticket|claim|code)(?:\s+(?:number|id))?\s*[:#]?\s*[\w/-]*"
    r"|(?:phone|mobile)(?:\s+number)?\s*[:#]?\s*[\d+ -]*"
    r"|\d{1,2}:\d{0,2}\s*[APap]?[Mm]?)", re.I,
)


@dataclass(frozen=True)
class TextSegment:
    text: str
    start: int
    end: int
    hard_split: bool = False


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise ValueError(f"{name} must be a positive integer") from None
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class StreamingTextSegmenter:
    """Pull-based, bounded text segmentation; each segment() call owns its input."""

    def __init__(
        self,
        target_chars: int | None = None,
        max_buffer_chars: int | None = None,
        *,
        protected_phrases: tuple[str, ...] = (),
    ) -> None:
        values = (
            dotenv_values(Path(__file__).resolve().parents[3] / ".env")
            if target_chars is None or max_buffer_chars is None
            else {}
        )
        self.target_chars = _positive_integer(
            _TARGET_SETTING,
            target_chars if target_chars is not None
            else values.get(_TARGET_SETTING) or DEFAULT_TARGET_CHARS,
        )
        self.max_buffer_chars = _positive_integer(
            _MAX_SETTING,
            max_buffer_chars if max_buffer_chars is not None
            else values.get(_MAX_SETTING) or DEFAULT_MAX_BUFFER_CHARS,
        )
        if self.target_chars > self.max_buffer_chars:
            raise ValueError(
                f"{_TARGET_SETTING} must not exceed {_MAX_SETTING}"
            )
        self._protected_phrases = protected_phrases

    async def segment(self, deltas: AsyncIterator[str]) -> AsyncIterator[str]:
        """Yield stripped phrases; flush a tail only after normal input exhaustion."""
        spans = self.segment_spans(deltas)
        try:
            async for span in spans:
                yield span.text
        finally:
            await spans.aclose()

    async def segment_spans(self, deltas: AsyncIterator[str]) -> AsyncIterator[TextSegment]:
        """Offsets refer to original Unicode characters, before speech preprocessing."""
        buffer = ""
        offset = 0
        continued_token = False
        primary_error: BaseException | None = None
        try:
            async for delta in deltas:
                if not isinstance(delta, str):
                    raise TypeError("Text deltas must be strings")
                # Identical text must segment identically regardless of delta size.
                for character in delta:
                    buffer += character
                    trimmed = len(buffer) - len(buffer.lstrip())
                    offset += trimmed
                    buffer = buffer.lstrip()
                    while cut := self._cut(buffer):
                        segment = buffer[:cut].strip()
                        hard_split = (
                            cut == self.max_buffer_chars
                            and not buffer[cut - 1].isspace()
                        )
                        if segment:
                            yield TextSegment(
                                segment, offset, offset + len(segment),
                                continued_token or hard_split,
                            )
                        continued_token = hard_split
                        remainder = buffer[cut:]
                        trimmed = len(remainder) - len(remainder.lstrip())
                        offset += cut + trimmed
                        buffer = remainder.lstrip()
            if buffer.strip():
                yield TextSegment(
                    buffer.strip(), offset, offset + len(buffer.rstrip()),
                    continued_token,
                )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            close = getattr(deltas, "aclose", None)
            if close is not None:
                try:
                    await close()
                except BaseException:
                    logger.exception("Text input cleanup failed")
                    if primary_error is None:
                        raise

    def _cut(self, text: str) -> int:
        sentence_end = self._sentence_end(text)
        if sentence_end:
            return sentence_end
        if len(text) >= self.target_chars:
            for index in range(min(len(text), self.target_chars) - 1, 0, -1):
                if text[index].isspace():
                    safe = self._protect_cut(text, index)
                    if safe:
                        return safe
                    break
            for index in range(self.target_chars, len(text)):
                if text[index].isspace():
                    safe = self._protect_cut(text, index)
                    if safe:
                        return safe
        if len(text) >= self.max_buffer_chars:
            return self.max_buffer_chars
        return 0

    def _protect_cut(self, text: str, cut: int) -> int:
        ranges = [(match.start(), match.end()) for match in _PROTECTED_PHRASE.finditer(text)]
        lower = text.casefold()
        for phrase in self._protected_phrases:
            folded = phrase.casefold()
            for start in range(len(text)):
                if start and text[start - 1].isalnum():
                    continue
                suffix = lower[start:]
                if suffix.startswith(folded):
                    ranges.append((start, start + len(phrase)))
                elif folded.startswith(suffix) and suffix:
                    ranges.append((start, len(text) + 1))
        for start, end in ranges:
            if start < cut < end:
                cut = min(cut, start)
        return cut

    @staticmethod
    def _sentence_end(text: str) -> int:
        index = 0
        while index < len(text):
            if text[index] not in ".?!":
                index += 1
                continue
            start = index
            while index < len(text) and text[index] in ".?!":
                index += 1
            punctuation_end = index
            while index < len(text) and text[index] in _CLOSERS:
                index += 1
            if index == len(text) or not text[index].isspace():
                continue
            punctuation = text[start:punctuation_end]
            if punctuation == ".":
                word = _WORD_BEFORE_PERIOD.search(text[:punctuation_end])
                if word is not None:
                    token = word.group(1)
                    if (
                        token.lower() in _ABBREVIATIONS
                        or len(token) == 1
                        or all(len(part) == 1 for part in token.split("."))
                    ):
                        continue
            elif set(punctuation) == {"."}:
                continue
            return index
        return 0
