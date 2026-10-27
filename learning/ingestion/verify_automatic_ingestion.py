
import os
from pathlib import Path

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

document_id = (
    "insurance-policy-documents/"
    "insurance-policy-eventgrid-test.pdf"
)

results = list(
    client.search(
        search_text="*",
        filter=f"document_id eq '{document_id}'",
        select=[
            "chunk_id",
            "document_name",
            "allowed_principals",
        ],
        top=100,
    )
)

print("[NEW DOCUMENT CHUNKS]", len(results))

if results:
    print("[DOCUMENT NAME]", results[0]["document_name"])
    print("[ACL PRINCIPALS]", results[0]["allowed_principals"])
else:
    print("[DOCUMENT NOT FOUND]")

assert len(results) == 30, (
    f"Expected 30 chunks, found {len(results)}"
)

print("[AUTOMATIC INGESTION VERIFICATION PASSED]")
