
from dataclasses import dataclass
from typing import Protocol

from voiceforge.guardrails.evidence_guardrail import (
    filter_retrieved_evidence,
)
from voiceforge.rag.models import (
    GroundedAnswer,
    RetrievedEvidence,
)


class EvidenceRetriever(Protocol):
    def retrieve(
        self,
        question: str,
        authorized_principals: list[str],
        top_k: int = 5,
    ) -> list[RetrievedEvidence]:
        ...


class AnswerGenerator(Protocol):
    def generate(
        self,
        question: str,
        evidence: list[RetrievedEvidence],
    ) -> GroundedAnswer:
        ...


@dataclass(frozen=True)
class GuardedRAGResult:
    status: str
    answer: GroundedAnswer | None
    accepted_chunk_ids: tuple[str, ...]
    rejected_chunk_ids: tuple[str, ...]
    accepted_evidence: tuple[RetrievedEvidence, ...] = ()


def run_guarded_rag(
    question: str,
    authorized_principals: list[str],
    retriever: EvidenceRetriever,
    generator: AnswerGenerator,
    top_k: int = 5,
) -> GuardedRAGResult:
    """
    Retrieve ACL-filtered evidence, remove recognized
    prompt-injection content, then generate a grounded answer.

    No generation occurs when no accepted evidence remains.
    """

    if not authorized_principals:
        raise PermissionError(
            "Authorized principals are required for retrieval."
        )

    evidence = retriever.retrieve(
        question=question,
        authorized_principals=authorized_principals,
        top_k=top_k,
    )

    filtered = filter_retrieved_evidence(evidence)

    accepted = list(filtered.accepted)

    if not accepted:
        return GuardedRAGResult(
            status="insufficient_evidence",
            answer=None,
            accepted_chunk_ids=(),
            accepted_evidence=(),
            rejected_chunk_ids=filtered.rejected_chunk_ids,
        )

    answer = generator.generate(
        question=question,
        evidence=accepted,
    )

    return GuardedRAGResult(
        status="completed",
        answer=answer,
        accepted_chunk_ids=tuple(
            item.chunk_id for item in accepted
        ),
        accepted_evidence=tuple(accepted),
        rejected_chunk_ids=filtered.rejected_chunk_ids,
    )
