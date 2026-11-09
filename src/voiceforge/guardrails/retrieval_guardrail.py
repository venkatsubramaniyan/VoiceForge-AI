
from dataclasses import dataclass

from voiceforge.guardrails.prompt_injection import (
    detect_prompt_injection,
)


@dataclass(frozen=True)
class RetrievalCheckResult:
    accepted_chunks: tuple[str, ...]
    rejected_count: int


def inspect_retrieved_chunks(
    chunks: list[str],
) -> RetrievalCheckResult:
    """
    Quarantine chunks containing recognized injection patterns.

    This is a learning-stage, deterministic guardrail.
    It does not guarantee detection of all malicious content.
    """

    accepted = []
    rejected_count = 0

    for chunk in chunks:
        result = detect_prompt_injection(chunk)

        if result.detected:
            rejected_count += 1
            continue

        accepted.append(chunk)

    return RetrievalCheckResult(
        accepted_chunks=tuple(accepted),
        rejected_count=rejected_count,
    )
