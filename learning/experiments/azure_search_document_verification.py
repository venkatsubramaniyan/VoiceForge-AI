
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

CHUNK_ID = (
    "7438f1fe4a3bcd31400c6355422ebe2e7"
    "fc900858331897098d0718b842bdba0"
)

client = SearchClient(
    endpoint=ENDPOINT,
    index_name=INDEX_NAME,
    credential=DefaultAzureCredential(),
)

# Retrieve the document using its unique chunk ID.
document = client.get_document(key=CHUNK_ID)

print("[DOCUMENT RETRIEVED]")
print("[CHUNK ID]", document["chunk_id"])
print("[DOCUMENT NAME]", document["document_name"])
print("[BLOB VERSION]", document["blob_version_id"])
print("[SOURCE PAGES]", document["page_numbers"])
print("[DOCUMENT TYPE]", document["document_type"])
print("[SECTION]", document["section_id"])
print("[ALLOWED PRINCIPALS]", len(document["allowed_principals"]))

print("\n[STORED CHUNK TEXT]")
print(document["content"])

assert document["chunk_id"] == CHUNK_ID
assert document["page_numbers"] == [2]
assert document["document_type"] == "brochure"
assert len(document["allowed_principals"]) == 1

print("\n[READ-AFTER-WRITE VERIFICATION PASSED]")
