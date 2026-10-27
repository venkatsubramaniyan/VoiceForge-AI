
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

question = (
    "What is the Caesarean delivery coverage "
    "for a 7.5 lakh sum insured policy?"
)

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

# Generate the query embedding only once.
response = embedding_client.embeddings.create(
    model="text-embedding-3-large",
    input=question,
    dimensions=3072,
)

query_vector = response.data[0].embedding

vector_query = VectorizedQuery(
    vector=query_vector,
    k_nearest_neighbors=5,
    fields="content_vector",
    kind="vector",
)

selected_fields = [
    "chunk_id",
    "content",
    "page_numbers",
]


def display_results(method, results):
    print(f"\n[{method}]")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Score:", result["@search.score"])
        print("Pages:", result["page_numbers"])
        print("Chunk ID:", result["chunk_id"][:16])
        print("Text:", result["content"][:300])


# 1. BM25 keyword retrieval
bm25_results = search_client.search(
    search_text=question,
    search_fields=["content"],
    query_type="simple",
    select=selected_fields,
    top=5,
)

display_results("BM25 RESULTS", bm25_results)


# 2. Pure vector retrieval
vector_results = search_client.search(
    vector_queries=[vector_query],
    select=selected_fields,
    top=5,
)

display_results("VECTOR RESULTS", vector_results)


# 3. Hybrid retrieval
hybrid_results = search_client.search(
    search_text=question,
    search_fields=["content"],
    vector_queries=[vector_query],
    select=selected_fields,
    top=5,
)

display_results("HYBRID RESULTS", hybrid_results)
