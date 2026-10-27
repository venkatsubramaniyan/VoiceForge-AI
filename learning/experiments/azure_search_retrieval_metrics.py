
import json
import math
from pathlib import Path

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI


SEARCH_ENDPOINT = "https://voiceforge-search-dev.search.windows.net"
INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

TOP_K = 3

DATASET_PATH = (
    Path(__file__).parent / "retrieval_ground_truth.json"
)

with DATASET_PATH.open(encoding="utf-8") as file:
    dataset = json.load(file)


# ---------- Evaluation metrics ----------

def precision_at_k(retrieved_ids, relevance, k):
    relevant_count = sum(
        relevance.get(chunk_id, 0) > 0
        for chunk_id in retrieved_ids[:k]
    )
    return relevant_count / k


def required_recall_at_k(retrieved_ids, required_ids, k):
    required = set(required_ids)

    if not required:
        return 0.0

    found = required.intersection(retrieved_ids[:k])
    return len(found) / len(required)


def dcg_at_k(retrieved_ids, relevance, k):
    return sum(
        (2 ** relevance.get(chunk_id, 0) - 1)
        / math.log2(rank + 2)
        for rank, chunk_id in enumerate(retrieved_ids[:k])
    )


def ndcg_at_k(retrieved_ids, relevance, k):
    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    ideal_dcg = sum(
        (2 ** grade - 1) / math.log2(rank + 2)
        for rank, grade in enumerate(ideal_grades)
    )

    if ideal_dcg == 0:
        return 0.0

    return dcg_at_k(retrieved_ids, relevance, k) / ideal_dcg


# ---------- Azure clients ----------

credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

embedding_client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider,
)

search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=credential,
)


# ---------- Run retrieval evaluation ----------

summary = {
    method: []
    for method in ("BM25", "VECTOR", "HYBRID")
}

for test in dataset["test_cases"]:
    question = test["question"]

    relevance = {
        item["chunk_id"]: item["relevance"]
        for item in test["evidence"]
    }

    required_ids = test["required_evidence"]

    response = embedding_client.embeddings.create(
        model="text-embedding-3-large",
        input=question,
        dimensions=3072,
    )

    query_vector = response.data[0].embedding

    def create_vector_query():
        return VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=5,
            fields="content_vector",
            kind="vector",
        )

    queries = {
        "BM25": {
            "search_text": question,
            "search_fields": ["content"],
        },
        "VECTOR": {
            "vector_queries": [create_vector_query()],
        },
        "HYBRID": {
            "search_text": question,
            "search_fields": ["content"],
            "vector_queries": [create_vector_query()],
        },
    }

    print(f"\n[QUESTION] {test['id']}: {question}")

    for method, options in queries.items():
        results = list(
            search_client.search(
                **options,
                select=["chunk_id"],
                top=TOP_K,
            )
        )

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        precision = precision_at_k(
            retrieved_ids, relevance, TOP_K
        )

        recall = required_recall_at_k(
            retrieved_ids, required_ids, TOP_K
        )

        ndcg = ndcg_at_k(
            retrieved_ids, relevance, TOP_K
        )

        summary[method].append(
            (precision, recall, ndcg)
        )

        print(
            f"[{method}] "
            f"P@3={precision:.3f} "
            f"RequiredRecall@3={recall:.3f} "
            f"NDCG@3={ndcg:.3f}"
        )


# ---------- Overall comparison ----------

print("\n[OVERALL RETRIEVAL METRICS]")

for method, scores in summary.items():
    count = len(scores)

    avg_precision = sum(
        score[0] for score in scores
    ) / count

    avg_recall = sum(
        score[1] for score in scores
    ) / count

    avg_ndcg = sum(
        score[2] for score in scores
    ) / count

    print(
        f"[{method}] "
        f"MeanP@3={avg_precision:.3f} "
        f"MeanRequiredRecall@3={avg_recall:.3f} "
        f"MeanNDCG@3={avg_ndcg:.3f}"
    )

print("[RETRIEVAL METRICS EVALUATION COMPLETED]")
