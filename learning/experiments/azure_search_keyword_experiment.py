
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

client = SearchClient(
    endpoint=ENDPOINT,
    index_name=INDEX_NAME,
    credential=DefaultAzureCredential(),
)

# Our first customer-style search query
#question = "outpatient consultation dental ophthalmic"

question = "what is property and casualty"

# Search only the actual chunk text.
results = client.search(
    search_text=question,
    query_type="simple",
    search_fields=["content"],
    select=["chunk_id", "content", "document_name", "page_numbers"],
    top=5,
)

print("[KEYWORD SEARCH]")
print("[QUESTION]", question)

result_count = 0

for result in results:
    result_count += 1

    print(f"\n--- RESULT {result_count} ---")
    print("Chunk ID:", result["chunk_id"])
    print("Relevance score:", result["@search.score"])
    print("Document:", result["document_name"])
    print("Pages:", result["page_numbers"])
    print("Content:", result["content"])

print("\n[TOTAL RESULTS]", result_count)
