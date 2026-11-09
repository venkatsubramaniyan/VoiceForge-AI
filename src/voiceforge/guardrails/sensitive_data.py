
import re
from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class DetectionResult:
    decision: Decision
    safe_text: str
    detected_types: tuple[str, ...]


BLOCK_MESSAGE = (
    "Please do not share passwords, PINs, passcodes, or security codes. "
    "You can continue without providing those details."
)

CARD_PATTERN = re.compile(
    r"(?<!\w)(?:\d[ -]?){12,18}\d(?!\w)"
)

SECRET_PATTERNS = {
    "PIN": re.compile(
        r"\b(?:atm\s+)?pin(?:\s+(?:number|code))?\s*"
        r"(?:is|:|=)\s*\d{4,6}\b",
        re.IGNORECASE,
    ),
    "CVV": re.compile(
        r"\b(?:cvv|cvc|security\s+code)\s*"
        r"(?:is|:|=)\s*\d{3,4}\b",
        re.IGNORECASE,
    ),
    "PASSWORD": re.compile(
        r"\b(?:my\s+)?password\s*(?:is|:|=)\s*\S+",
        re.IGNORECASE,
    ),
    "OTP": re.compile(
        r"\b(?:my\s+)?(?:otp|one[- ]time\s+(?:password|code)|verification\s+code)"
        r"\s*(?:is|:|=)\s*\d{4,8}\b",
        re.IGNORECASE,
    ),
    "PASSCODE": re.compile(
        r"\b(?:my\s+)?(?:security\s+)?pass[\s-]?code\s*"
        r"(?:is|:|=|to)\s*[\"']?[a-z0-9][a-z0-9!@#$%^&*_-]*"
        r"(?=$|[\s.,!?;:'\"])",
        re.IGNORECASE,
    ),
}


def is_valid_card_number(value: str) -> bool:
    digits = re.sub(r"\D", "", value)

    if not 13 <= len(digits) <= 19:
        return False

    if len(set(digits)) == 1:
        return False

    total = 0

    for index, char in enumerate(reversed(digits)):
        digit = int(char)

        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9

        total += digit

    return total % 10 == 0


def detect_sensitive_data(text: str) -> DetectionResult:
    detected_types = []

    # Check secrets first. Never return raw text on BLOCK.
    for secret_type, pattern in SECRET_PATTERNS.items():
        if pattern.search(text):
            detected_types.append(secret_type)

    if detected_types:
        return DetectionResult(
            decision=Decision.BLOCK,
            safe_text=BLOCK_MESSAGE,
            detected_types=tuple(detected_types),
        )

    # Mask payment card numbers before passing text downstream.
    card_detected = False

    def redact_card(match: re.Match[str]) -> str:
        nonlocal card_detected

        if is_valid_card_number(match.group()):
            card_detected = True
            return "[REDACTED_CARD]"

        return match.group()

    sanitized = CARD_PATTERN.sub(redact_card, text)

    if card_detected:
        return DetectionResult(
            decision=Decision.REDACT,
            safe_text=sanitized,
            detected_types=("CREDIT_CARD",),
        )

    return DetectionResult(
        decision=Decision.ALLOW,
        safe_text=text,
        detected_types=(),
    )
