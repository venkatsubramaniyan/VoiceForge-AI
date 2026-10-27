
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.rag.retrieval import AzureSearchRetrievalService


SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

# Existing development principal used when indexing
# the 30 chunks. This value belongs only in this test.
AUTHORIZED_PRINCIPAL = (
    "c9fcc8ac-5e4f-4602-bcde-861665c41a32"
)

# A test identity absent from document ACLs.
UNAUTHORIZED_PRINCIPAL = "acl-integration-denied-test"

QUESTION = "What are the delivery benefits?"


credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

embedding_client = OpenAI(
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
    embedding_client=embedding_client,
    embedding_deployment="text-embedding-3-large",
)


# Test 1: Authorized principal
print("\n[TEST 1 - AUTHORIZED ACCESS]")

authorized_results = retrieval_service.retrieve(
    question=QUESTION,
    authorized_principals=[AUTHORIZED_PRINCIPAL],
    top_k=3,
)

assert len(authorized_results) > 0

print("[DOCUMENTS RETURNED]", len(authorized_results))
print("[AUTHORIZED ACCESS PASSED]")


# Test 2: Unauthorized principal
print("\n[TEST 2 - UNAUTHORIZED ACCESS]")

unauthorized_results = retrieval_service.retrieve(
    question=QUESTION,
    authorized_principals=[UNAUTHORIZED_PRINCIPAL],
    top_k=3,
)

assert len(unauthorized_results) == 0

print("[DOCUMENTS RETURNED]", len(unauthorized_results))
print("[UNAUTHORIZED ACCESS PASSED]")


# Test 3: Missing authorization
print("\n[TEST 3 - MISSING AUTHORIZATION]")

try:
    retrieval_service.retrieve(
        question=QUESTION,
        authorized_principals=[],
        top_k=3,
    )
except PermissionError:
    print("[MISSING AUTHORIZATION DENIED]")
else:
    raise AssertionError(
        "Retrieval should reject missing authorization"
    )


print("\n[ACL INTEGRATION VALIDATION PASSED]")
