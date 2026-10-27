
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator
from voiceforge.rag.evaluation import RagQualityEvaluator


# --------------------------------------------------
# Azure configuration
# --------------------------------------------------

SEARCH_ENDPOINT = (
    "https://voiceforge-search-dev.search.windows.net"
)

INDEX_NAME = "voiceforge-insurance-chunks-dev"

OPENAI_ENDPOINT = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

# Development test principal.
# In production, this comes from the trusted
# authorization layer, not the customer request.
AUTHORIZED_PRINCIPALS = [
    "c9fcc8ac-5e4f-4602-bcde-861665c41a32"
]

TEST_QUESTIONS = [
    {
        "id": "Q1",
        "question": (
            "What is the Caesarean delivery limit "
            "for 7.5 lakh sum insured?"
        ),
    },
    {
        "id": "Q2",
        "question": (
            "What are the Caesarean delivery "
            "benefits and eligibility conditions?"
        ),
    },
    {
        "id": "Q3",
        "question": (
            "What is the vehicle insurance premium "
            "for a Toyota Corolla?"
        ),
    },
]


# --------------------------------------------------
# Initialize Azure clients
# --------------------------------------------------

credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

openai_client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider,
)

search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=credential,
)


# --------------------------------------------------
# Initialize reusable RAG components
# --------------------------------------------------

retrieval_service = AzureSearchRetrievalService(
    search_client=search_client,
    embedding_client=openai_client,
    embedding_deployment="text-embedding-3-large",
)

answer_generator = GroundedAnswerGenerator(
    client=openai_client,
    deployment="gpt-5-mini",
)

quality_evaluator = RagQualityEvaluator(
    client=openai_client,
    deployment="gpt-5-mini",
)


# --------------------------------------------------
# Run evaluation
# --------------------------------------------------

print("\n[RAG QUALITY EVALUATOR EXPERIMENT]")

for test in TEST_QUESTIONS:

    question = test["question"]

    print("\n" + "=" * 60)
    print("[TEST]", test["id"])
    print("[QUESTION]", question)

    # Step 1: Retrieve authorized evidence.
    evidence = retrieval_service.retrieve(
        question=question,
        authorized_principals=AUTHORIZED_PRINCIPALS,
        top_k=5,
    )

    print("[EVIDENCE RETRIEVED]", len(evidence))

    # Step 2: Generate a grounded answer.
    answer = answer_generator.generate(
        question=question,
        evidence=evidence,
    )

    print("[ANSWER]", answer.answer)
    print(
        "[SUFFICIENT EVIDENCE]",
        answer.has_sufficient_evidence,
    )
    print("[CITATION COUNT]", len(answer.citations))

    # Step 3: Evaluate the generated answer.
    assessment = quality_evaluator.evaluate(
        question=question,
        answer=answer,
        evidence=evidence,
    )

    print("\n[QUALITY ASSESSMENT]")
    print("[FAITHFUL]", assessment.faithful)
    print(
        "[CITATIONS SUPPORT ANSWER]",
        assessment.citations_support_answer,
    )
    print(
        "[UNSUPPORTED CLAIMS]",
        assessment.unsupported_claims,
    )
    print("[EXPLANATION]", assessment.explanation)

    # Verify structured evaluation output.
    assert isinstance(assessment.faithful, bool)

    assert isinstance(
        assessment.citations_support_answer,
        bool,
    )

    assert isinstance(
        assessment.unsupported_claims,
        list,
    )

    assert assessment.explanation.strip()

    print("[EVALUATION RESULT VALIDATED]")


print("\n[RAG QUALITY EVALUATOR EXPERIMENT COMPLETED]")
