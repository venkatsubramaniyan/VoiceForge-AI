
from dataclasses import dataclass

from voiceforge.guardrails.guarded_rag import (
    AnswerGenerator,
    EvidenceRetriever,
    run_guarded_rag,
)
from voiceforge.guardrails.output_guardrail import (
    SAFE_FALLBACK,
    validate_output,
)
from voiceforge.rag.models import SourceCitation


@dataclass(frozen=True)
class SafeRAGResponse:
    allowed: bool
    answer: str
    reason: str
    citations: tuple[SourceCitation, ...]
    rejected_chunk_ids: tuple[str, ...]


def generate_safe_rag_response(
    question: str,
    authorized_principals: list[str],
    retriever: EvidenceRetriever,
    generator: AnswerGenerator,
    top_k: int = 5,
) -> SafeRAGResponse:
    """
    Run guarded retrieval and validate the generated answer.

    Never expose citations when output validation fails.
    """

    result = run_guarded_rag(
        question=question,
        authorized_principals=authorized_principals,
        retriever=retriever,
        generator=generator,
        top_k=top_k,
    )

    if result.answer is None:
        return SafeRAGResponse(
            allowed=False,
            answer=SAFE_FALLBACK,
            reason="INSUFFICIENT_EVIDENCE",
            citations=(),
            rejected_chunk_ids=result.rejected_chunk_ids,
        )

    validation = validate_output(
        answer=result.answer,
        accepted_evidence=result.accepted_evidence,
    )

    if not validation.allowed:
        return SafeRAGResponse(
            allowed=False,
            answer=validation.safe_answer,
            reason=validation.reason,
            citations=(),
            rejected_chunk_ids=result.rejected_chunk_ids,
        )

    evidence_by_id = {
        item.chunk_id: item
        for item in result.accepted_evidence
    }
    trusted_citations = tuple(
        SourceCitation(
            chunk_id=evidence_by_id[citation.chunk_id].chunk_id,
            document_id=evidence_by_id[citation.chunk_id].document_id,
            document_name=evidence_by_id[citation.chunk_id].document_name,
            blob_version_id=evidence_by_id[citation.chunk_id].blob_version_id,
            page_numbers=evidence_by_id[citation.chunk_id].page_numbers,
        )
        for citation in result.answer.citations
    )

    return SafeRAGResponse(
        allowed=True,
        answer=validation.safe_answer,
        reason=validation.reason,
        citations=trusted_citations,
        rejected_chunk_ids=result.rejected_chunk_ids,
    )
