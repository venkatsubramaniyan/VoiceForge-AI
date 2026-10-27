
import os
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

client = SearchClient(
    endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
    index_name=os.environ["AZURE_SEARCH_INDEX_NAME"],
    credential=DefaultAzureCredential(),
)

# Retrieve all indexed chunks.
results = client.search(
    search_text="*",
    select=["document_id", "document_name"],
    include_total_count=True,
)

document_counts = Counter()

total_chunks = results.get_count()

for result in results:
    document_id = result["document_id"]
    document_counts[document_id] += 1

print("\n[AZURE AI SEARCH - DOCUMENT SUMMARY]")

for document, count in sorted(document_counts.items()):
    print(f"{document}: {count} chunks")

print("\n[TOTAL DOCUMENTS]", len(document_counts))
print("[TOTAL INDEXED CHUNKS]", total_chunks)
print("[CHUNKS RETRIEVED]", sum(document_counts.values()))
