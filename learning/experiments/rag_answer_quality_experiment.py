

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator


# Azure configuration
SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

# Existing development identity used for integration testing.
# Production permissions will come from the authorization layer.
AUTHORIZED_PRINCIPALS = [
    "c9fcc8ac-5e4f-4602-bcde-861665c41a32"
]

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

retrieval_service = AzureSearchRetrievalService(
    search_client=search_client,
    embedding_client=openai_client,
    embedding_deployment="text-embedding-3-large",
)

answer_generator = GroundedAnswerGenerator(
    client=openai_client,
    deployment="gpt-5-mini",
)


TEST_QUESTIONS = [
    "What is the Caesarean delivery limit for 7.5 lakh sum insured?",
    "What are the Caesarean delivery benefits and eligibility conditions?",
    "What is the vehicle insurance premium for a Toyota Corolla?",
]

for question in TEST_QUESTIONS:
    print("\n" + "=" * 60)
    print("[QUESTION]", question)

    evidence = retrieval_service.retrieve(
        question=question,
        authorized_principals=AUTHORIZED_PRINCIPALS,
        top_k=5,
    )

    answer = answer_generator.generate(
        question=question,
        evidence=evidence,
    )

    print("[ANSWER]", answer.answer)
    print("[SUFFICIENT EVIDENCE]", answer.has_sufficient_evidence)
    print("[CITATION COUNT]", len(answer.citations))

    evidence_by_id = {
        item.chunk_id: item
        for item in evidence
    }

    # Validate that every citation references retrieved evidence.
    for citation in answer.citations:
        assert citation.chunk_id in evidence_by_id

        source = evidence_by_id[citation.chunk_id]

        assert citation.document_id == source.document_id
        assert citation.blob_version_id == source.blob_version_id
        assert citation.page_numbers == source.page_numbers

        print("[CITED DOCUMENT]", citation.document_name)
        print("[CITED PAGES]", citation.page_numbers)
        print("[SUPPORTING TEXT]", source.content[:1200])

    if answer.has_sufficient_evidence:
        assert answer.citations, (
            "Answer marked sufficient without citations"
        )
    else:
        assert not answer.citations

    print("[CITATION STRUCTURE VALIDATED]")

print("\n[RAG QUALITY INSPECTION COMPLETED]")
