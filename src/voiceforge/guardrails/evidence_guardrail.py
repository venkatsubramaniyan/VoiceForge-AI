
from dataclasses import dataclass

from voiceforge.guardrails.prompt_injection import (
    detect_untrusted_document_instruction,
)
from voiceforge.rag.models import RetrievedEvidence


@dataclass(frozen=True)
class EvidenceGuardrailResult:
    accepted: tuple[RetrievedEvidence, ...]
    rejected_chunk_ids: tuple[str, ...]


def filter_retrieved_evidence(
    evidence: list[RetrievedEvidence],
) -> EvidenceGuardrailResult:
    """
    Inspect retrieved RAG evidence for known injection patterns.

    Accepted evidence retains its original metadata and citations.
    Rejected evidence is excluded from downstream generation.

    This is a learning-stage pattern-based filter.
    """

    accepted = []
    rejected_ids = []

    for item in evidence:
        detection = detect_untrusted_document_instruction(
            item.content
        )

        if detection.detected:
            rejected_ids.append(item.chunk_id)
            continue

        accepted.append(item)

    return EvidenceGuardrailResult(
        accepted=tuple(accepted),
        rejected_chunk_ids=tuple(rejected_ids),
    )
