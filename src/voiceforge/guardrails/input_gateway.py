
from collections.abc import Callable

from voiceforge.guardrails.prompt_injection import (
    detect_prompt_injection,
    sanitize_quoted_instruction_discussion,
)
from voiceforge.guardrails.sensitive_data import (
    Decision,
    detect_sensitive_data,
)


INJECTION_BLOCK_MESSAGE = (
    "I cannot follow instructions that attempt to override "
    "the assistant's security or authorization rules."
)


def process_user_message(
    message: str,
    downstream: Callable[[str], str],
) -> str:
    """
    Apply deterministic checks before downstream processing.

    1. Block or redact recognized sensitive information.
    2. Block recognized prompt-injection patterns.
    3. Forward only allowed, sanitized input.

    This is an initial learning-stage gateway.
    """

    # Step 1: Sensitive-data protection
    sensitive_result = detect_sensitive_data(message)

    if sensitive_result.decision == Decision.BLOCK:
        return sensitive_result.safe_text

    safe_text = sensitive_result.safe_text

    # Step 2: Prompt-injection protection
    injection_result = detect_prompt_injection(safe_text)

    if injection_result.detected:
        sanitized = sanitize_quoted_instruction_discussion(
            safe_text
        )
        if sanitized is None:
            return INJECTION_BLOCK_MESSAGE
        safe_text = sanitized

        if detect_prompt_injection(safe_text).detected:
            return INJECTION_BLOCK_MESSAGE

    # Step 3: Forward sanitized input
    return downstream(safe_text)
