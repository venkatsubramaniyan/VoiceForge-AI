
from collections.abc import Sequence

from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI

from voiceforge.rag.acl import build_acl_filter
from voiceforge.rag.models import RetrievedEvidence


class AzureSearchRetrievalService:
    """Hybrid retrieval with mandatory ACL filtering."""

    def __init__(
        self,
        search_client: SearchClient,
        embedding_client: OpenAI,
        embedding_deployment: str,
    ):
        self.search_client = search_client
        self.embedding_client = embedding_client
        self.embedding_deployment = embedding_deployment

    def retrieve(
        self,
        question: str,
        authorized_principals: Sequence[str],
        top_k: int = 5,
    ) -> list[RetrievedEvidence]:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")

        # Authorization filter is mandatory.
        acl_filter = build_acl_filter(
            authorized_principals
        )

        # Convert the question into an embedding.
        response = self.embedding_client.embeddings.create(
            model=self.embedding_deployment,
            input=question,
            dimensions=3072,
        )

        vector_query = VectorizedQuery(
            vector=response.data[0].embedding,
            k_nearest_neighbors=max(top_k, 10),
            fields="content_vector",
            kind="vector",
        )

        # Hybrid search with authorization filtering.
        results = self.search_client.search(
            search_text=question,
            search_fields=["content"],
            vector_queries=[vector_query],
            vector_filter_mode="preFilter",
            filter=acl_filter,
            select=[
                "chunk_id",
                "document_id",
                "document_name",
                "blob_version_id",
                "page_numbers",
                "content",
            ],
            top=top_k,
        )

        return [
            RetrievedEvidence(
                chunk_id=item["chunk_id"],
                document_id=item["document_id"],
                document_name=item["document_name"],
                blob_version_id=item["blob_version_id"],
                page_numbers=item["page_numbers"],
                content=item["content"],
            )
            for item in results
        ]
