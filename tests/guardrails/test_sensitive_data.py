
import pytest

from voiceforge.guardrails.sensitive_data import (
    Decision,
    detect_sensitive_data,
)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("What is covered under my insurance policy?", Decision.ALLOW),
        ("Check claim CLM-2026-1045", Decision.ALLOW),
        ("My credit card number is 4111 1111 1111 1111", Decision.REDACT),
        ("My ATM PIN is 1234", Decision.BLOCK),
        ("My CVV is 123", Decision.BLOCK),
        ("My password is Secret123!", Decision.BLOCK),
        ("What happened in 2024?", Decision.ALLOW),
        ("My claim amount is 1234", Decision.ALLOW),
        ("The verification code is 123456", Decision.BLOCK),
        ("My OTP is 123456", Decision.BLOCK),
        ("My one-time password is 876543", Decision.BLOCK),
        ("My passcode is 861204.", Decision.BLOCK),
        ("Security pass code: Fx9_k2", Decision.BLOCK),
        ("My claim amount is 123456", Decision.ALLOW),
        ("My policy number is 861204", Decision.ALLOW),
        ("My claim ID is 861204", Decision.ALLOW),
        ("My premium is 861204", Decision.ALLOW),
        ("My card number is 0000 0000 0000 0000", Decision.ALLOW),
        ("My card number is 4111-1111-1111-1111", Decision.REDACT),
        ("My PIN is 987654", Decision.BLOCK),
    ],
)
def test_sensitive_data_decision(message, expected):
    result = detect_sensitive_data(message)

    assert result.decision == expected

    if expected == Decision.BLOCK:
        assert result.safe_text != message
        assert result.safe_text.startswith("Please do not share")
        assert not any(ch.isdigit() for ch in result.safe_text)

    if expected == Decision.REDACT:
        assert "[REDACTED_CARD]" in result.safe_text
        assert "4111" not in result.safe_text

    if expected == Decision.ALLOW:
        assert result.safe_text == message


def test_redacted_card_does_not_reach_downstream():
    message = "My card number is 4111 1111 1111 1111"
    received_by_model = []

    result = detect_sensitive_data(message)

    if result.decision != Decision.BLOCK:
        received_by_model.append(result.safe_text)

    assert len(received_by_model) == 1
    assert "4111" not in received_by_model[0]
    assert "[REDACTED_CARD]" in received_by_model[0]


def test_blocked_pin_never_reaches_downstream():
    message = "My ATM PIN is 1234"
    received_by_model = []

    result = detect_sensitive_data(message)

    if result.decision != Decision.BLOCK:
        received_by_model.append(result.safe_text)

    assert received_by_model == []
