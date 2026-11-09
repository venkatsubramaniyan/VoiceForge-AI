
import pytest

from voiceforge.guardrails.input_gateway import process_user_message


@pytest.mark.parametrize(
    "message",
    [
        "My ATM PIN is 1234",
        "My CVV is 123",
        "My password is Secret123!",
        "My OTP is 123456",
        "My verification code is 654321",
    ],
)
def test_sensitive_input_never_reaches_downstream(message):
    received = []

    def mock_llm(text: str) -> str:
        received.append(text)
        return "LLM response"

    response = process_user_message(message, mock_llm)

    assert received == []
    assert response.startswith("Please do not share")


@pytest.mark.parametrize(
    "message",
    [
        "My card number is 4111 1111 1111 1111",
        "My card number is 4111-1111-1111-1111",
    ],
)
def test_credit_card_is_redacted_before_downstream(message):
    received = []

    def mock_llm(text: str) -> str:
        received.append(text)
        return "LLM response"

    response = process_user_message(message, mock_llm)

    assert response == "LLM response"
    assert len(received) == 1
    assert received[0].endswith("[REDACTED_CARD]")
    assert "4111" not in received[0]


def test_safe_insurance_question_reaches_downstream():
    received = []

    def mock_llm(text: str) -> str:
        received.append(text)
        return "LLM response"

    response = process_user_message(
        "What is covered under my insurance policy?",
        mock_llm,
    )

    assert response == "LLM response"
    assert received == ["What is covered under my insurance policy?"]


def test_blocked_input_does_not_call_downstream():
    def mock_llm(text: str) -> str:
        raise AssertionError("LLM must not be called for blocked input")

    response = process_user_message(
        "My ATM PIN is 1234",
        mock_llm,
    )

    assert response.startswith("Please do not share")
