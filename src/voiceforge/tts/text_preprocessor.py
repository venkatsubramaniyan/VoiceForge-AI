"""Conservative English speech forms; the original transcript is never rewritten."""

import calendar
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from .settings import enabled, settings


_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
_MONTHS = tuple(calendar.month_name)


def number(value: int, indian: bool = False) -> str:
    if value < 20:
        return _SMALL[value]
    if value < 100:
        return _TENS[value // 10] + (" " + number(value % 10) if value % 10 else "")
    scales = (
        ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred"))
        if indian else
        ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred"))
    )
    for divisor, name in scales:
        if value >= divisor:
            return number(value // divisor, indian) + " " + name + (
                " " + number(value % divisor, indian) if value % divisor else ""
            )
    raise ValueError("Unsupported number")


def identifier(value: str) -> str:
    names = {"-": "dash", "/": "slash", "+": "plus"}
    return " ".join(
        _SMALL[int(char)] if char.isascii() and char.isdigit()
        else names.get(char, char.upper())
        for char in value if not char.isspace()
    )


@dataclass(frozen=True)
class Pronunciation:
    spoken: str
    ipa: str | None = None


@dataclass(frozen=True)
class TextPreprocessor:
    active: bool = False
    locale: str = "en-IN"
    date_order: str = "preserve"
    pronunciations: dict[str, Pronunciation] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.locale not in {"en-IN", "en-US", "en-GB"}:
            raise ValueError("Normalization locale must be en-IN, en-US or en-GB")
        if self.date_order not in {"preserve", "DMY", "MDY"}:
            raise ValueError("Date order must be preserve, DMY or MDY")
        for token, entry in self.pronunciations.items():
            if not token.strip() or not entry.spoken.strip():
                raise ValueError("Pronunciation keys and spoken forms must be nonempty")

    @classmethod
    def from_env(cls) -> "TextPreprocessor":
        values = settings()
        entries: dict[str, Pronunciation] = {}
        configured = values.get("VOICEFORGE_TTS_PRONUNCIATION_FILE")
        if configured:
            root = Path(__file__).resolve().parents[3]
            with (root / configured).open(encoding="utf-8") as source:
                corpus = json.load(source)
            if not isinstance(corpus, dict):
                raise ValueError("Pronunciation file must contain an object")
            for token, entry in corpus.items():
                if (
                    not isinstance(token, str) or not isinstance(entry, dict)
                    or not isinstance(entry.get("spoken"), str)
                    or (entry.get("ipa") is not None and not isinstance(entry["ipa"], str))
                ):
                    raise ValueError("Invalid pronunciation entry")
                entries[token] = Pronunciation(entry["spoken"], entry.get("ipa"))
        return cls(
            active=enabled("VOICEFORGE_TTS_NORMALIZATION"),
            locale=values.get("VOICEFORGE_TTS_NORMALIZATION_LOCALE") or "en-IN",
            date_order=values.get("VOICEFORGE_TTS_DATE_ORDER") or "preserve",
            pronunciations=entries,
        )

    def normalize(self, text: str) -> str:
        if not self.active:
            return text
        # A single substitution pass prevents generated speech forms from being
        # reinterpreted (especially identifiers and pronunciation replacements).
        patterns = [
            r"(?P<id>\b(?:(?:phone|mobile)(?:\s+number)?\s*[:#]?\s+\+?\d[\d -]*\d"
            r"|(?:policy|account|ticket|claim|code)(?:\s+(?:number|id))?"
            r"\s*[:#]?\s+(?=[A-Za-z0-9/-]*\d)[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*))",
            r"(?P<year>\byear(?:\s+is)?\s+\d{4}\b)",
            r"(?P<date>\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b)",
            r"(?P<time>\b\d{1,2}:\d{2}(?:\s*[APap][Mm])?\b)",
            r"(?P<money>(?<!\w)(?:INR|USD|GBP|EUR|Rs\.?|[\u20b9$\u00a3\u20ac])"
            r"\s*\d(?:[\d,]*\d)?(?:\.\d+)?(?!\w|[.,]\d))",
            r"(?P<percent>(?<![\w.-])-?\d+(?:\.\d+)?%)",
            r"(?P<decimal>(?<![\w.-])-?\d+\.\d+\b)",
            r"(?P<code>\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b)",
            r"(?P<abbr>\b(?:Dr\.|Mr\.|Mrs\.|Ms\.|Prof\.|e\.g\.|i\.e\.)(?!\w))",
            r"(?P<integer>(?<![\w.,/-])-?\d+(?![\w,/-]|\.\d))",
        ]
        if self.pronunciations:
            keys = sorted(self.pronunciations, key=len, reverse=True)
            patterns.insert(0, r"(?P<override>(?<!\w)(?:" + "|".join(
                re.escape(key) for key in keys
            ) + r")(?!\w))")
        pattern = re.compile("|".join(patterns), re.IGNORECASE)

        def substitute(match: re.Match[str]) -> str:
            value = match.group()
            kind = match.lastgroup
            if kind == "override":
                return next(entry.spoken for key, entry in self.pronunciations.items()
                            if key.casefold() == value.casefold())
            if kind == "id":
                label = re.match(
                    r"(?:policy|account|ticket|claim|phone|mobile|code)"
                    r"(?:\s+(?:number|id))?\s*[:#]?\s+", value, re.I,
                )
                assert label is not None
                return label.group() + identifier(value[label.end():])
            if kind == "code":
                return identifier(value)
            if kind == "year":
                label, year = value.rsplit(" ", 1)
                return label + " " + number(int(year))
            if kind == "date":
                try:
                    if "-" in value:
                        year, month, day = map(int, value.split("-"))
                    elif self.date_order == "preserve":
                        return value
                    else:
                        a, b, year = map(int, value.split("/"))
                        day, month = (a, b) if self.date_order == "DMY" else (b, a)
                    date(year, month, day)
                    return f"{number(day)} {_MONTHS[month]} {number(year)}"
                except ValueError:
                    return value
            if kind == "time":
                parsed = re.fullmatch(r"(\d{1,2}):(\d{2})(?:\s*([APap][Mm]))?", value)
                assert parsed is not None
                hour, minute = int(parsed[1]), int(parsed[2])
                suffix = parsed[3]
                if minute > 59 or hour > (12 if suffix else 23) or (suffix and hour == 0):
                    return value
                return number(hour) + (
                    " oh " + number(minute) if 0 < minute < 10
                    else " " + number(minute) if minute else " o'clock"
                ) + (" " + " ".join(suffix.upper()) if suffix else "")
            if kind == "money":
                parsed = re.fullmatch(r"(INR|USD|GBP|EUR|Rs\.?|[\u20b9$\u00a3\u20ac])\s*(.+)", value, re.I)
                assert parsed is not None
                amount = parsed[2]
                if "." in amount and len(amount.rsplit(".", 1)[1]) > 2:
                    return value
                if not self._valid_grouping(amount.split(".")[0]):
                    return value
                major, _, minor = amount.replace(",", "").partition(".")
                if len(major) > 12 or (len(major) > 1 and major.startswith("0")):
                    return value
                symbol = parsed[1].upper()
                unit, fraction = (
                    ("rupees", "paise") if symbol in {"INR", "RS", "RS.", "\u20b9"}
                    else ("dollars", "cents") if symbol in {"USD", "$"}
                    else ("pounds", "pence") if symbol in {"GBP", "\u00a3"}
                    else ("euros", "cents")
                )
                if int(major) == 1:
                    unit = {"rupees": "rupee", "dollars": "dollar",
                            "pounds": "pound", "euros": "euro"}[unit]
                if minor and int(minor.ljust(2, "0")) == 1:
                    fraction = {"paise": "paisa", "cents": "cent", "pence": "penny"}[fraction]
                return number(int(major), self.locale == "en-IN") + " " + unit + (
                    " and " + number(int(minor.ljust(2, "0"))) + " " + fraction
                    if minor and int(minor) else ""
                )
            if kind in {"decimal", "percent", "integer"}:
                numeric = value.rstrip("%")
                negative = numeric.startswith("-")
                numeric = numeric.lstrip("-")
                integer, _, fractional = numeric.partition(".")
                if (
                    len(integer) > 12 or (len(integer) > 1 and integer.startswith("0"))
                    or (kind == "integer" and len(integer) == 4)
                ):
                    return value
                return ("minus " if negative else "") + number(int(integer)) + (
                    " point " + " ".join(_SMALL[int(c)] for c in fractional)
                    if fractional else ""
                ) + (" percent" if kind == "percent" else "")
            abbreviations = {
                "dr.": "Doctor", "mr.": "Mister", "mrs.": "Missus", "ms.": "Ms",
                "prof.": "Professor", "e.g.": "for example", "i.e.": "that is",
            }
            return abbreviations[value.lower()]

        return pattern.sub(substitute, text)

    def _valid_grouping(self, amount: str) -> bool:
        if "," not in amount:
            return True
        return bool(
            re.fullmatch(r"\d{1,3}(?:,\d{3})+", amount)
            or (self.locale == "en-IN" and re.fullmatch(r"\d{1,2}(?:,\d{2})*,\d{3}", amount))
        )

    def ssml(self, text: str, voice: str) -> str:
        """Only trusted dictionary IPA becomes markup; everything else is escaped."""
        for value in (text, voice, *(entry.spoken for entry in self.pronunciations.values()),
                      *(entry.ipa or "" for entry in self.pronunciations.values())):
            if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", value):
                raise ValueError("SSML contains invalid XML characters")
        parts: list[str] = []
        cursor = 0
        keys = [key for key, entry in self.pronunciations.items() if entry.ipa]
        pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True))
            + r")(?!\w)", re.I,
        ) if self.active and keys else None
        for match in pattern.finditer(text) if pattern else ():
            entry = next(entry for key, entry in self.pronunciations.items()
                         if key.casefold() == match.group().casefold())
            parts.append(escape(self.normalize(text[cursor:match.start()])))
            parts.append(
                '<phoneme alphabet="ipa" ph=' + quoteattr(entry.ipa or "")
                + ">" + escape(match.group()) + "</phoneme>"
            )
            cursor = match.end()
        parts.append(escape(self.normalize(text[cursor:])))
        return (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang='
            + quoteattr(self.locale) + "><voice name=" + quoteattr(voice) + ">"
            + "".join(parts) + "</voice></speak>"
        )
