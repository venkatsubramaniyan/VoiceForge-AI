
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator


SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

# Integration-test configuration only.
# The production service will receive trusted authorization
# context from the application's security layer.
AUTHORIZED_PRINCIPALS = [
    "c9fcc8ac-5e4f-4602-bcde-861665c41a32"
]

UNAUTHORIZED_PRINCIPALS = [
    "acl-integration-denied-test"
]

QUESTION = (
    "What is the Caesarean delivery limit "
    "for a 7.5 lakh sum insured policy?"
)


# --------------------------------------------------
# 1. Configure Azure clients
# --------------------------------------------------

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
    index_name=INDEX_NAME,
    credential=credential,
)


# --------------------------------------------------
# 2. Initialize reusable RAG services
# --------------------------------------------------

retrieval_service = AzureSearchRetrievalService(
    search_client=search_client,
    embedding_client=openai_client,
    embedding_deployment="text-embedding-3-large",
)

answer_generator = GroundedAnswerGenerator(
    client=openai_client,
    deployment="gpt-5-mini",
)


# --------------------------------------------------
# 3. Authorized retrieval and answer generation
# --------------------------------------------------

print("\n[TEST 1 - AUTHORIZED RAG]")

evidence = retrieval_service.retrieve(
    question=QUESTION,
    authorized_principals=AUTHORIZED_PRINCIPALS,
    top_k=5,
)

assert evidence, "Expected authorized evidence"

answer = answer_generator.generate(
    question=QUESTION,
    evidence=evidence,
)

print("[EVIDENCE RETRIEVED]", len(evidence))
print("[ANSWER]", answer.answer)
print("[SUFFICIENT EVIDENCE]", answer.has_sufficient_evidence)
print("[CITATIONS RETURNED]", len(answer.citations))

assert answer.has_sufficient_evidence
assert answer.citations

evidence_by_id = {
    item.chunk_id: item
    for item in evidence
}

for citation in answer.citations:
    assert citation.chunk_id in evidence_by_id

    source = evidence_by_id[citation.chunk_id]

    assert citation.document_id == source.document_id
    assert citation.document_name == source.document_name
    assert citation.blob_version_id == source.blob_version_id
    assert citation.page_numbers == source.page_numbers

    print(
        "[CITATION]",
        citation.document_name,
        "pages:",
        citation.page_numbers,
        "chunk:",
        citation.chunk_id[:16],
    )

print("[AUTHORIZED RAG VALIDATION PASSED]")


# --------------------------------------------------
# 4. Unauthorized retrieval and answer generation
# --------------------------------------------------

print("\n[TEST 2 - UNAUTHORIZED RAG]")

unauthorized_evidence = retrieval_service.retrieve(
    question=QUESTION,
    authorized_principals=UNAUTHORIZED_PRINCIPALS,
    top_k=5,
)

assert len(unauthorized_evidence) == 0

unauthorized_answer = answer_generator.generate(
    question=QUESTION,
    evidence=unauthorized_evidence,
)

assert not unauthorized_answer.has_sufficient_evidence
assert unauthorized_answer.citations == []
assert unauthorized_answer.answer == (
    "Insufficient information in the available documents."
)

print("[UNAUTHORIZED EVIDENCE]", len(unauthorized_evidence))
print("[UNAUTHORIZED ANSWER]", unauthorized_answer.answer)
print("[UNAUTHORIZED CITATIONS]", len(unauthorized_answer.citations))
print("[UNAUTHORIZED RAG VALIDATION PASSED]")


print("\n[END-TO-END RAG INTEGRATION VALIDATION PASSED]")
