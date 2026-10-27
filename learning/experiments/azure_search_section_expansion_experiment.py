
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

# Manually verified section membership.
# This is experimental, not yet production classification.
DELIVERY_SECTION = {
    "section_id": "delivery-and-newborn",
    "section_heading": "Delivery and New Born Cover",
    "chunk_ids": [
        # General delivery coverage, page 7
        "651bd925f6f510b5a0c498054a53e8388c2fc451b649bee4c81385c680512315",

        # Delivery benefits table, page 8
        "6a84031a5a202d2f21d543357c2cfec21f9e9a57d85f044247108d636710f45e",

        # Waiting period and eligibility, page 8
        "2f392c1d7d0f489f6736329ccdd71612d0d4f0d7d2c3710de0a7a5111a625945",
    ],
}

client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=DefaultAzureCredential(),
)

print("\n[SECTION EVIDENCE EXPANSION EXPERIMENT]")
print("[SECTION]", DELIVERY_SECTION["section_heading"])

evidence = []

for chunk_id in DELIVERY_SECTION["chunk_ids"]:
    document = client.get_document(
        key=chunk_id,
        selected_fields=[
            "chunk_id",
            "document_id",
            "blob_version_id",
            "page_numbers",
            "content",
        ],
    )

    evidence.append(document)

# Never combine chunks from different source versions.
document_ids = {
    item["document_id"]
    for item in evidence
}

blob_versions = {
    item["blob_version_id"]
    for item in evidence
}

assert len(evidence) == 3
assert len(document_ids) == 1
assert len(blob_versions) == 1

assert {
    item["chunk_id"] for item in evidence
} == set(DELIVERY_SECTION["chunk_ids"])

for index, document in enumerate(evidence, start=1):
    print(f"\n[EVIDENCE {index}]")
    print("[PAGES]", document["page_numbers"])
    print("[CHUNK ID]", document["chunk_id"][:16])
    print("[CONTENT]", document["content"][:350])

print("\n[RELATED CHUNKS RETRIEVED]", len(evidence))
print("[SAME SOURCE DOCUMENT]", True)
print("[SAME BLOB VERSION]", True)
print("[SECTION EVIDENCE VALIDATION PASSED]")
