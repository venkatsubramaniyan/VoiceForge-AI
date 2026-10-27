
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

TEST_CASES = [
    {
        "id": "Q1",
        "question": (
            "What is the Caesarean delivery limit "
            "for 7.5 lakh sum insured?"
        ),
        "expected_phrases": [
            "7,50,000/-",
            "40,000/-",
            "Caesarean",
        ],
    },
    {
        "id": "Q2",
        "question": (
            "What is the waiting period for "
            "delivery and newborn cover?"
        ),
        "expected_phrases": [
            "waiting period",
            "24 months",
            "delivery",
        ],
    },
    {
        "id": "Q3",
        "question": "What are the key exclusions of this policy?",
        "expected_phrases": [
            "diagnostics and evaluation",
            "unproven treatments",
        ],
    },
    {
        "id": "Q4",
        "question": "What is property and casualty insurance?",
        "expected_phrases": [],
    },
]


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


def has_expected_evidence(result, expected_phrases):
    """Simple evidence-presence check for our experiment."""
    content = result["content"].lower()

    return all(
        phrase.lower() in content
        for phrase in expected_phrases
    )


for test in TEST_CASES:
    question = test["question"]

    print(f"\n========== {test['id']} ==========")
    print("Question:", question)

    # One query embedding, reused for vector and hybrid.
    response = embedding_client.embeddings.create(
        model="text-embedding-3-large",
        input=question,
        dimensions=3072,
    )

    vector_query = VectorizedQuery(
        vector=response.data[0].embedding,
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
            "vector_queries": [vector_query],
        },
        "HYBRID": {
            "search_text": question,
            "search_fields": ["content"],
            "vector_queries": [vector_query],
        },
    }

    for method, search_options in queries.items():
        results = list(
            search_client.search(
                **search_options,
                select=["chunk_id", "content", "page_numbers"],
                top=3,
            )
        )

        print(f"\n[{method}]")

        first_hit_rank = None

        for rank, result in enumerate(results, start=1):
            if test["expected_phrases"]:
                matched = has_expected_evidence(
                    result,
                    test["expected_phrases"],
                )
            else:
                matched = False

            if matched and first_hit_rank is None:
                first_hit_rank = rank

            print(
                f"Rank {rank} | "
                f"Pages {result['page_numbers']} | "
                f"Score {result['@search.score']:.4f} | "
                f"Evidence match: {matched}"
            )
            print("Preview:", result["content"][:120])

        if test["expected_phrases"]:
            print("[HIT@3]", int(first_hit_rank is not None))
            print("[FIRST HIT RANK]", first_hit_rank)
        else:
            print("[OUT-OF-SCOPE TEST]")
            print(
                "Returned results:", len(results),
                "- relevance requires manual assessment"
            )
