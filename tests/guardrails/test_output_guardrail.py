import pytest

from voiceforge.guardrails.output_guardrail import (
    SAFE_FALLBACK,
    SENSITIVE_OUTPUT_MESSAGE,
    validate_output,
)
from voiceforge.rag.models import (
    GroundedAnswer,
    RetrievedEvidence,
    SourceCitation,
)


ACCEPTED_EVIDENCE = (
    RetrievedEvidence(
        chunk_id="chunk-001",
        document_id="policy-001",
        document_name="insurance-policy.pdf",
        page_numbers=[3],
        blob_version_id="version-001",
        content="Hospitalization is covered under this policy.",
    ),
    RetrievedEvidence(
        chunk_id="chunk-002",
        document_id="policy-002",
        document_name="benefits.pdf",
        page_numbers=[8],
        blob_version_id="version-002",
        content="Emergency care is covered.",
    ),
)


def make_citation(chunk_id: str = "chunk-001") -> SourceCitation:
    source = next(
        item
        for item in ACCEPTED_EVIDENCE
        if item.chunk_id == chunk_id
    )
    return SourceCitation(
        chunk_id=source.chunk_id,
        document_id=source.document_id,
        document_name=source.document_name,
        page_numbers=source.page_numbers,
        blob_version_id=source.blob_version_id,
    )


def make_answer(
    text: str = "Hospitalization is covered under this policy.",
    sufficient: bool = True,
    citations: list[SourceCitation] | None = None,
) -> GroundedAnswer:
    return GroundedAnswer(
        answer=text,
        has_sufficient_evidence=sufficient,
        citations=[make_citation()] if citations is None else citations,
    )


def test_valid_grounded_answer():
    answer = make_answer()

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is True
    assert result.reason == "PASSED"
    assert result.safe_answer == answer.answer


def test_insufficient_evidence():
    answer = make_answer(
        sufficient=False,
        citations=[],
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "INSUFFICIENT_EVIDENCE"
    assert result.safe_answer == SAFE_FALLBACK


def test_missing_citations():
    answer = make_answer(citations=[])

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "MISSING_CITATIONS"
    assert result.safe_answer == SAFE_FALLBACK


def test_invalid_citation():
    answer = make_answer(
        citations=[
            SourceCitation(
                chunk_id="rejected-chunk",
                document_id="policy-001",
                document_name="insurance-policy.pdf",
                page_numbers=[3],
                blob_version_id="version-001",
            )
        ]
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "INVALID_CITATION"
    assert result.safe_answer == SAFE_FALLBACK


@pytest.mark.parametrize(
    "metadata",
    [
        {"document_id": "attacker-document"},
        {"document_name": "fabricated.pdf"},
        {"blob_version_id": "invented-version"},
        {"page_numbers": [999]},
    ],
)
def test_citation_metadata_must_match_retrieved_evidence(metadata):
    source = ACCEPTED_EVIDENCE[0]
    citation_values = {
        "chunk_id": source.chunk_id,
        "document_id": source.document_id,
        "document_name": source.document_name,
        "blob_version_id": source.blob_version_id,
        "page_numbers": source.page_numbers,
    }
    citation_values.update(metadata)
    answer = make_answer(
        citations=[SourceCitation(**citation_values)]
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "INVALID_CITATION"
    assert result.safe_answer == SAFE_FALLBACK


def test_chunk_ids_without_source_metadata_fail_closed():
    result = validate_output(
        make_answer(),
        accepted_chunk_ids=("chunk-001", "chunk-002"),
    )

    assert result.allowed is False
    assert result.reason == "UNVERIFIABLE_CITATION"
    assert result.safe_answer == SAFE_FALLBACK


def test_credit_card_redacted():
    answer = make_answer(
        text="Your card number is 4111 1111 1111 1111."
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is True
    assert result.reason == "SENSITIVE_CONTENT_REDACTED"
    assert "[REDACTED_CARD]" in result.safe_answer
    assert "4111" not in result.safe_answer


def test_pin_disclosure_blocked():
    answer = make_answer(
        text="Your ATM PIN is 1234."
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "SENSITIVE_CONTENT_BLOCKED"
    assert result.safe_answer == SENSITIVE_OUTPUT_MESSAGE
    assert "1234" not in result.safe_answer


def test_passcode_disclosure_blocked():
    answer = make_answer(
        text="The verification passcode is 861204."
    )

    result = validate_output(answer, ACCEPTED_EVIDENCE)

    assert result.allowed is False
    assert result.reason == "SENSITIVE_CONTENT_BLOCKED"
    assert result.safe_answer == SENSITIVE_OUTPUT_MESSAGE
    assert "861204" not in result.safe_answer
