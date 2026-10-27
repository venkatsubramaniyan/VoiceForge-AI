
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

EXPECTED_DOCUMENT_ID = (
    "insurance-policy-documents/"
    "star-first-comprehensive-policy.pdf"
)

EXPECTED_BLOB_VERSION = "2026-10-25T14:46:59.0227756Z"

client = SearchClient(
    endpoint=ENDPOINT,
    index_name=INDEX_NAME,
    credential=DefaultAzureCredential(),
)

# Step 1: Get the document count directly from Azure.
document_count = client.get_document_count()

# Step 2: Retrieve all indexed records without keyword filtering.
results = client.search(
    search_text="*",
    select=[
        "chunk_id",
        "document_id",
        "blob_version_id",
        "page_numbers",
        "content",
    ],
    top=30,
)

documents = list(results)

# Step 3: Validate the retrieved records.
unique_ids = {
    document["chunk_id"]
    for document in documents
}

valid_sources = all(
    document["document_id"] == EXPECTED_DOCUMENT_ID
    and document["blob_version_id"] == EXPECTED_BLOB_VERSION
    for document in documents
)

complete_documents = all(
    document["page_numbers"]
    and document["content"].strip()
    for document in documents
)

print("\n[AZURE AI SEARCH BATCH VERIFICATION]")
print("[INDEX DOCUMENT COUNT]", document_count)
print("[RETRIEVED DOCUMENTS]", len(documents))
print("[UNIQUE CHUNK IDS]", len(unique_ids))
print("[SOURCE METADATA VALID]", valid_sources)
print("[CONTENT AND PAGES VALID]", complete_documents)

assert document_count == 30
assert len(documents) == 30
assert len(unique_ids) == 30
assert valid_sources
assert complete_documents

print("[BATCH READ VERIFICATION PASSED]")
