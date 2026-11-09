
import os
from pathlib import Path

from dotenv import load_dotenv

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.guardrails.guarded_rag import run_guarded_rag
from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator


# --------------------------------------------------
# 1. Load existing VoiceForge AI settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(
            f"Missing required setting: {name}"
        )

    return value


SEARCH_ENDPOINT = required_setting(
    "VOICEFORGE_SEARCH_ENDPOINT"
)
SEARCH_INDEX = required_setting(
    "VOICEFORGE_SEARCH_INDEX"
)
OPENAI_ENDPOINT = required_setting(
    "VOICEFORGE_OPENAI_ENDPOINT"
)
EMBEDDING_DEPLOYMENT = required_setting(
    "VOICEFORGE_EMBEDDING_DEPLOYMENT"
)
CHAT_DEPLOYMENT = required_setting(
    "VOICEFORGE_CHAT_DEPLOYMENT"
)

# Development fixture only.
# Never accept these principals directly from user input.
AUTHORIZED_PRINCIPALS = [
    value.strip()
    for value in required_setting(
        "VOICEFORGE_EVAL_PRINCIPALS"
    ).split(",")
    if value.strip()
]

if not AUTHORIZED_PRINCIPALS:
    raise RuntimeError(
        "At least one authorized principal is required."
    )


# --------------------------------------------------
# 2. Reuse Module 9 Azure authentication approach
# --------------------------------------------------

def create_services():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    openai_client = OpenAI(
        base_url=OPENAI_ENDPOINT,
        api_key=token_provider,
    )

    search_client = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=SEARCH_INDEX,
        credential=credential,
    )

    retriever = AzureSearchRetrievalService(
        search_client=search_client,
        embedding_client=openai_client,
        embedding_deployment=EMBEDDING_DEPLOYMENT,
    )

    generator = GroundedAnswerGenerator(
        client=openai_client,
        deployment=CHAT_DEPLOYMENT,
    )

    return retriever, generator


# --------------------------------------------------
# 3. Run guarded RAG and verify citations
# --------------------------------------------------

def main() -> None:
    question = "What are the delivery benefits?"

    print("--- REAL GUARDED RAG INTEGRATION ---")

    retriever, generator = create_services()

    result = run_guarded_rag(
        question=question,
        authorized_principals=AUTHORIZED_PRINCIPALS,
        retriever=retriever,
        generator=generator,
        top_k=5,
    )

    print("Workflow status:", result.status)
    print(
        "Accepted evidence chunks:",
        len(result.accepted_chunk_ids),
    )
    print(
        "Rejected evidence chunks:",
        len(result.rejected_chunk_ids),
    )

    # Rejected evidence must never also be accepted.
    accepted_ids = set(result.accepted_chunk_ids)
    rejected_ids = set(result.rejected_chunk_ids)

    assert accepted_ids.isdisjoint(rejected_ids), (
        "Rejected chunks must not appear in accepted evidence."
    )

    if result.status == "insufficient_evidence":
        assert result.answer is None
        assert not result.accepted_chunk_ids

        print("No acceptable evidence available.")
        print("Generator correctly skipped.")
        print("REAL GUARDED RAG: PASSED")
        return

    assert result.status == "completed"
    assert result.answer is not None

    grounded = result.answer

    print(
        "Sufficient evidence:",
        grounded.has_sufficient_evidence,
    )
    print("Citation count:", len(grounded.citations))

    # Check citations against the surviving evidence.
    for citation in grounded.citations:
        assert citation.chunk_id in accepted_ids, (
            "Answer cited evidence that was not accepted."
        )

        assert citation.chunk_id not in rejected_ids, (
            "Answer cited quarantined evidence."
        )

    if grounded.has_sufficient_evidence:
        assert grounded.citations, (
            "A sufficiently grounded answer requires citations."
        )
    else:
        assert not grounded.citations, (
            "An insufficient-evidence answer should not cite sources."
        )

    print("Citation integrity: PASSED")
    print("Rejected evidence exclusion: PASSED")
    print("REAL GUARDED RAG: PASSED")


if __name__ == "__main__":
    main()
