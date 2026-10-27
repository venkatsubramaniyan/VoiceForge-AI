
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SearchableField,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)


ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

credential = DefaultAzureCredential()

client = SearchIndexClient(
    endpoint=ENDPOINT,
    credential=credential,
)

# Define the searchable document structure.
fields = [
    SimpleField(
        name="chunk_id",
        type=SearchFieldDataType.String,
        key=True,
    ),
    SimpleField(
        name="document_id",
        type=SearchFieldDataType.String,
        filterable=True,
    ),
    SimpleField(
        name="blob_version_id",
        type=SearchFieldDataType.String,
        filterable=True,
    ),
    SimpleField(
        name="section_id",
        type=SearchFieldDataType.String,
        filterable=True,
    ),
    SearchableField(
        name="section_heading",
        type=SearchFieldDataType.String,
    ),
    SimpleField(
        name="document_name",
        type=SearchFieldDataType.String,
    ),
    SimpleField(
        name="document_type",
        type=SearchFieldDataType.String,
        filterable=True,
    ),
    SearchField(
        name="page_numbers",
        type=SearchFieldDataType.Collection(
            SearchFieldDataType.Int32
        ),
        retrievable=True,
    ),
    SearchableField(
        name="content",
        type=SearchFieldDataType.String,
    ),
    SearchField(
        name="content_vector",
        type=SearchFieldDataType.Collection(
            SearchFieldDataType.Single
        ),
        searchable=True,
        retrievable=False,
        vector_search_dimensions=3072,
        vector_search_profile_name="insurance-vector-profile",
    ),
    SimpleField(
        name="allowed_principals",
        type=SearchFieldDataType.Collection(
            SearchFieldDataType.String
        ),
        filterable=True,
    ),
]

# Configure approximate nearest-neighbor search.
vector_search = VectorSearch(
    algorithms=[
        HnswAlgorithmConfiguration(
            name="insurance-hnsw"
        )
    ],
    profiles=[
        VectorSearchProfile(
            name="insurance-vector-profile",
            algorithm_configuration_name="insurance-hnsw",
        )
    ],
)

index = SearchIndex(
    name=INDEX_NAME,
    fields=fields,
    vector_search=vector_search,
)

# Create a new index; fail rather than overwrite
# an existing index.
created_index = client.create_index(index)

print("[INDEX CREATED]", created_index.name)
print("[FIELD COUNT]", len(created_index.fields))

print("\n[INDEX FIELDS]")
for field in created_index.fields:
    print("-", field.name)
