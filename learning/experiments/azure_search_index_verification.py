
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient


ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

client = SearchIndexClient(
    endpoint=ENDPOINT,
    credential=DefaultAzureCredential(),
)

# Retrieve the schema from Azure AI Search.
index = client.get_index(INDEX_NAME)

print("[INDEX VERIFIED]", index.name)
print("[FIELD COUNT]", len(index.fields))

# Inspect the embedding vector field.
vector_field = next(
    field for field in index.fields
    if field.name == "content_vector"
)

print("[VECTOR DIMENSIONS]", vector_field.vector_search_dimensions)
print("[VECTOR PROFILE]", vector_field.vector_search_profile_name)

print("\n[VECTOR ALGORITHMS]")
for algorithm in index.vector_search.algorithms:
    print(algorithm.name, "-", algorithm.kind)

print("\n[FILTERABLE METADATA]")
for field in index.fields:
    if field.filterable:
        print("-", field.name)
