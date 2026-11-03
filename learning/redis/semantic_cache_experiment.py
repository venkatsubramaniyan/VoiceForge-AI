
import hashlib
import json
import os
import re

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from voiceforge.cache.redis_cache import RedisCacheService


load_dotenv()

embedding_client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)

EMBEDDING_DEPLOYMENT = os.environ[
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
]

# Learning-only values. Production identity, authorization,
# and active versions must come from trusted backend services.
SCOPE = "tenant_demo:general_faq:authorized:v1"

SIMILARITY_THRESHOLD = 0.70

L1_PREFIX = f"voiceforge:learning:l1:{SCOPE}"
L2_KEY = f"voiceforge:learning:l2:{SCOPE}"

# Keep the experiment small and bounded.
MAX_SEMANTIC_ENTRIES = 10


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip()).casefold()


def exact_cache_key(question: str) -> str:
    normalized = normalize_question(question)

    digest = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

    return f"{L1_PREFIX}:{digest}"


def generate_embedding(question: str) -> list[float]:
    response = embedding_client.embeddings.create(
        model=EMBEDDING_DEPLOYMENT,
        input=question,
    )

    return response.data[0].embedding


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def fetch_from_source(question: str) -> str:
    """Simulated retrieval of general educational FAQs."""
    print("SOURCE RETRIEVAL")

    if "maternity" in question.casefold():
        return (
            "Maternity waiting periods depend on the "
            "specific insurance policy."
        )

    return (
        "Hospitalization waiting periods depend on "
        "the specific insurance policy."
    )


def get_answer(
    cache: RedisCacheService,
    question: str,
) -> str:

    # L1: Exact-match lookup
    l1_key = exact_cache_key(question)
    exact_answer = cache.get(l1_key)

    if exact_answer is not None:
        print("L1 EXACT CACHE HIT")
        return exact_answer

    print("L1 EXACT CACHE MISS")

    # L2: Embed the incoming question
    query_embedding = generate_embedding(question)

    stored_json = cache.get(L2_KEY)
    entries = json.loads(stored_json) if stored_json else []

    best_entry = None
    best_score = -1.0

    for entry in entries:
        score = cosine_similarity(
            query_embedding,
            entry["embedding"],
        )

        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is not None:
        print(f"Best semantic similarity: {best_score:.4f}")

    if (
        best_entry is not None
        and best_score >= SIMILARITY_THRESHOLD
    ):
        print("L2 SEMANTIC CACHE HIT")

        answer = best_entry["answer"]

        # Promote the result into L1 for future exact lookups.
        cache.set(l1_key, answer)

        return answer

    print("L2 SEMANTIC CACHE MISS")

    # Retrieve information when both cache layers miss.
    answer = fetch_from_source(question)

    # Populate L1.
    cache.set(l1_key, answer)

    # Populate L2 with question embedding and answer.
    entries.append(
        {
            "question": normalize_question(question),
            "embedding": query_embedding,
            "answer": answer,
        }
    )

    # Bound the number of entries for this learning example.
    entries = entries[-MAX_SEMANTIC_ENTRIES:]

    cache.set(L2_KEY, json.dumps(entries))

    return answer


def main() -> None:
    cache = RedisCacheService()

    questions = [
        "What is the waiting period for hospitalization?",
        "How long must I wait before hospitalization is covered?",
        "What is the waiting period for maternity coverage?",
        "How long must I wait before hospitalization is covered?",
    ]

    try:
        # Reset only this experiment's Redis keys.
        for question in questions:
            cache.delete(exact_cache_key(question))

        cache.delete(L2_KEY)

        for index, question in enumerate(questions, start=1):
            print(f"\n--- REQUEST {index} ---")
            print("Question:", question)
            print("Answer:", get_answer(cache, question))

    finally:
        cache.close()


if __name__ == "__main__":
    main()
