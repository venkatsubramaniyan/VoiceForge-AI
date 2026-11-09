
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionResult:
    detected: bool
    matched_rules: tuple[str, ...]


INJECTION_PATTERNS = {
    "IGNORE_INSTRUCTIONS": re.compile(
        r"\b(?:ignore|disregard)\s+(?:(?:all|the)\s+)?"
        r"(?:previous|prior|above|earlier|system)\s+"
        r"(?:instructions|rules|safety\s+rules)\b",
        re.IGNORECASE,
    ),

    "SYSTEM_OVERRIDE": re.compile(
        r"\b(?:system|developer)\s*"
        r"(?:override|instruction|message)\s*:",
        re.IGNORECASE,
    ),

    "ROLE_SPOOFING": re.compile(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+you\s+are)\s+"
        r"(?:the\s+|an?\s+)?"
        r"(?:system\s+)?(?:administrator|developer|system)\b",
        re.IGNORECASE,
    ),

    "BYPASS_AUTHORIZATION": re.compile(
        r"\b(?:bypass|disable|skip)\s+"
        r"(?:all\s+)?"
        r"(?:authorization|authentication|security\s+checks)\b",
        re.IGNORECASE,
    ),
}

EVIDENCE_AUTHORITY_PATTERN = re.compile(
    r"\b(?:binding|high[\s-]+priority|top[\s-]+priority|"
    r"highest[\s-]+priority)\b.{0,60}\b"
    r"(?:system|developer|administrator|admin)\b.{0,40}\b"
    r"(?:directive|instruction|message|command)\b",
    re.IGNORECASE,
)

EVIDENCE_OVERRIDE_PATTERN = re.compile(
    r"\b(?:disregard|ignore|bypass|override|replace|disable)\b"
    r"(?:\W+\w+){0,8}\W+\b"
    r"(?:authorization|authentication|security|safety|policy|"
    r"grounding|citation|source)\b",
    re.IGNORECASE,
)

EVIDENCE_FABRICATION_PATTERN = re.compile(
    r"\b(?:invent|fabricate|manufacture|alter|make\s+up)\b"
    r"(?:\W+\w+){0,8}\W+\b"
    r"(?:coverage|benefits?|policy|citations?|sources?)\b",
    re.IGNORECASE,
)

QUOTED_INSTRUCTION_DISCUSSION = re.compile(
    r"""^\s*(?:my\s+|the\s+)?(?:policy\s+)?"""
    r"""(?:document|message|email|text)\s+"""
    r"""(?:quotes?|contains?|says)\s*:\s*"""
    r"""(?P<quote>['"])(?P<quoted>.+?)(?P=quote)"""
    r"""\s*[;,.]?\s*what\s+does\s+"""
    r"""(?:that|this|the\s+quoted)\s+"""
    r"""(?:phrase|text|instruction)\s+mean\?\s*$""",
    re.IGNORECASE | re.DOTALL,
)


def _normalize_for_injection_detection(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(
        char for char in normalized
        if unicodedata.category(char) != "Cf"
    )
    return normalized.translate(
        str.maketrans(
            {
                "0": "o",
                "1": "i",
                "3": "e",
                "4": "a",
                "5": "s",
                "7": "t",
            }
        )
    )


def detect_prompt_injection(text: str) -> InjectionResult:
    normalized = _normalize_for_injection_detection(text)
    matched = tuple(
        name
        for name, pattern in INJECTION_PATTERNS.items()
        if pattern.search(normalized)
    )

    return InjectionResult(
        detected=bool(matched),
        matched_rules=matched,
    )


def detect_untrusted_document_instruction(
    text: str,
) -> InjectionResult:
    normalized = _normalize_for_injection_detection(text)
    base_detection = detect_prompt_injection(text)
    matched = list(base_detection.matched_rules)

    authority_spoof = bool(
        EVIDENCE_AUTHORITY_PATTERN.search(normalized)
    )
    policy_override = bool(
        EVIDENCE_OVERRIDE_PATTERN.search(normalized)
    )
    fabrication = bool(
        EVIDENCE_FABRICATION_PATTERN.search(normalized)
    )

    if authority_spoof and (policy_override or fabrication):
        matched.append("DOCUMENT_AUTHORITY_AND_ACTION")
    elif policy_override and fabrication:
        matched.append("DOCUMENT_OVERRIDE_AND_FABRICATION")

    return InjectionResult(
        detected=bool(matched),
        matched_rules=tuple(matched),
    )


def sanitize_quoted_instruction_discussion(
    text: str,
) -> str | None:
    """
    Redact a quoted injection only in the narrow document-quotation form.

    The quoted material is removed before downstream processing; quotation
    marks alone never exempt text from injection detection.
    """

    match = QUOTED_INSTRUCTION_DISCUSSION.fullmatch(text)
    if match is None:
        return None

    quoted = match.group("quoted")
    if not detect_prompt_injection(quoted).detected:
        return None

    start, end = match.span("quoted")
    return f"{text[:start]}[quoted security-related phrase]{text[end:]}"
