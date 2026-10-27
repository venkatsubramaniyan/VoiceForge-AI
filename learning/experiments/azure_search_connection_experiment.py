
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient


endpoint = "https://voiceforge-search-dev.search.windows.net"

credential = DefaultAzureCredential()

client = SearchIndexClient(
    endpoint=endpoint,
    credential=credential,
)

# Read-only operation: list existing indexes
index_names = list(client.list_index_names())

print("[CONNECTION SUCCESSFUL]")
print("[INDEX COUNT]", len(index_names))
print("[INDEX NAMES]", index_names)
