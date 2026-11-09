
from dataclasses import dataclass

from voiceforge.guardrails.sensitive_data import (
    Decision,
    detect_sensitive_data,
)
from voiceforge.rag.models import GroundedAnswer, RetrievedEvidence


SAFE_FALLBACK = (
    "I cannot provide a verified answer from the "
    "available insurance policy information."
)

SENSITIVE_OUTPUT_MESSAGE = (
    "I cannot display sensitive authentication information."
)


@dataclass(frozen=True)
class OutputGuardrailResult:
    allowed: bool
    safe_answer: str
    reason: str


def validate_output(
    answer: GroundedAnswer,
    accepted_evidence: (
        tuple[RetrievedEvidence, ...] | tuple[str, ...] | None
    ) = None,
    *,
    accepted_chunk_ids: tuple[str, ...] | None = None,
) -> OutputGuardrailResult:
    """
    Validate an insurance answer before returning it
    to the customer.

    Checks:
    1. Evidence sufficiency
    2. Citation integrity
    3. Recognized sensitive information

    No LLM calls are made.
    """

    # 1. Require sufficient evidence.
    if not answer.has_sufficient_evidence:
        return OutputGuardrailResult(
            allowed=False,
            safe_answer=SAFE_FALLBACK,
            reason="INSUFFICIENT_EVIDENCE",
        )

    # 2. Require citations to match the trusted retrieved source metadata.
    if not answer.citations:
        return OutputGuardrailResult(
            allowed=False,
            safe_answer=SAFE_FALLBACK,
            reason="MISSING_CITATIONS",
        )

    if accepted_evidence is None:
        accepted_evidence = (
            accepted_chunk_ids
            if accepted_chunk_ids is not None
            else ()
        )
    elif accepted_chunk_ids is not None:
        return OutputGuardrailResult(
            allowed=False,
            safe_answer=SAFE_FALLBACK,
            reason="UNVERIFIABLE_CITATION",
        )

    if any(
        not isinstance(item, RetrievedEvidence)
        for item in accepted_evidence
    ):
        return OutputGuardrailResult(
            allowed=False,
            safe_answer=SAFE_FALLBACK,
            reason="UNVERIFIABLE_CITATION",
        )

    for citation in answer.citations:
        matching = [
            item
            for item in accepted_evidence
            if item.chunk_id == citation.chunk_id
        ]
        if len(matching) != 1:
            return OutputGuardrailResult(
                allowed=False,
                safe_answer=SAFE_FALLBACK,
                reason="INVALID_CITATION",
            )

        source = matching[0]
        if (
            citation.document_id != source.document_id
            or citation.document_name != source.document_name
            or citation.blob_version_id != source.blob_version_id
            or citation.page_numbers != source.page_numbers
        ):
            return OutputGuardrailResult(
                allowed=False,
                safe_answer=SAFE_FALLBACK,
                reason="INVALID_CITATION",
            )

    # 3. Inspect generated text for sensitive content.
    result = detect_sensitive_data(answer.answer)

    if result.decision == Decision.BLOCK:
        return OutputGuardrailResult(
            allowed=False,
            safe_answer=SENSITIVE_OUTPUT_MESSAGE,
            reason="SENSITIVE_CONTENT_BLOCKED",
        )

    if result.decision == Decision.REDACT:
        return OutputGuardrailResult(
            allowed=True,
            safe_answer=result.safe_text,
            reason="SENSITIVE_CONTENT_REDACTED",
        )

    return OutputGuardrailResult(
        allowed=True,
        safe_answer=answer.answer,
        reason="PASSED",
    )
