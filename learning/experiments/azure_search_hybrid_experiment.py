
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI


SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

credential = DefaultAzureCredential()

# Authenticate with Azure OpenAI.
token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

embedding_client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider,
)

question = (
    "Does this insurance plan include "
    "dental and eye consultations?"
)

# Step 1: Convert the customer's question into a vector.
response = embedding_client.embeddings.create(
    model="text-embedding-3-large",
    input=question,
    dimensions=3072,
)

query_vector = response.data[0].embedding

assert len(query_vector) == 3072

print("[QUERY EMBEDDING DIMENSIONS]", len(query_vector))

# Step 2: Configure vector similarity search.
vector_query = VectorizedQuery(
    vector=query_vector,
    k_nearest_neighbors=5,
    fields="content_vector",
    kind="vector",
)

# Step 3: Search Azure AI Search.
search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=credential,
)

results = search_client.search(
    search_text=question,
    search_fields=["content"],
    vector_queries=[vector_query],
    select=[
        "chunk_id",
        "content",
        "document_name",
        "page_numbers",
    ],
    top=5,
)

print("\n[HYBRID SEARCH]")
print("[QUESTION]", question)

result_count = 0

for result in results:
    result_count += 1

    print(f"\n--- RESULT {result_count} ---")
    print("Chunk ID:", result["chunk_id"])
    print("Hybrid RRF score:", result["@search.score"])
    print("Document:", result["document_name"])
    print("Pages:", result["page_numbers"])
    print("Content:", result["content"])

print("\n[TOTAL RESULTS]", result_count)
