
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient

client = SearchClient(
    endpoint="https://voiceforge-search-dev.search.windows.net",
    index_name="voiceforge-insurance-chunks-dev",
    credential=DefaultAzureCredential(),
)

# Inspect candidate evidence on the relevant pages.
target_pages = {7, 8, 12, 13}

results = client.search(
    search_text="*",
    select=["chunk_id", "page_numbers", "content"],
    top=30,
)

documents = list(results)

for document in sorted(
    documents,
    key=lambda item: (
        min(item["page_numbers"]),
        item["chunk_id"],
    ),
):
    pages = document["page_numbers"]

    if not target_pages.intersection(pages):
        continue

    print("\n" + "=" * 60)
    print("CHUNK ID:", document["chunk_id"])
    print("PAGES:", pages)
    print("CONTENT:")
    print(document["content"][:1800])
