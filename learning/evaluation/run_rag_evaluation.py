
import json
import os
from pathlib import Path

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator
from voiceforge.rag.evaluation import RagQualityEvaluator
from voiceforge.rag.correctness import judge_correctness


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = (
    Path(__file__).parent / "rag_evaluation_dataset.json"
)

SEARCH_ENDPOINT = os.getenv(
    "VOICEFORGE_SEARCH_ENDPOINT",
    "https://voiceforge-search-dev.search.windows.net",
)

INDEX_NAME = os.getenv(
    "VOICEFORGE_SEARCH_INDEX",
    "voiceforge-insurance-chunks-dev",
)

OPENAI_ENDPOINT = os.getenv(
    "VOICEFORGE_OPENAI_ENDPOINT",
    "https://voiceforge-foundry-eastus-dev.openai.azure.com/openai/v1/",
)

EMBEDDING_DEPLOYMENT = os.getenv(
    "VOICEFORGE_EMBEDDING_DEPLOYMENT",
    "text-embedding-3-large",
)

CHAT_DEPLOYMENT = os.getenv(
    "VOICEFORGE_CHAT_DEPLOYMENT",
    "gpt-5-mini",
)

# Evaluation access comes from trusted operator configuration.
# Never accept authorized principals from a customer question.
raw_principals = os.environ.get(
    "VOICEFORGE_EVAL_PRINCIPALS",
    "",
)

AUTHORIZED_PRINCIPALS = [
    principal.strip()
    for principal in raw_principals.split(",")
    if principal.strip()
]

if not AUTHORIZED_PRINCIPALS:
    raise RuntimeError(
        "Set VOICEFORGE_EVAL_PRINCIPALS before running"
    )


# --------------------------------------------------
# 2. Initialize Azure clients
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
# 3. Initialize reusable RAG services
# --------------------------------------------------

retrieval_service = AzureSearchRetrievalService(
    search_client=search_client,
    embedding_client=openai_client,
    embedding_deployment=EMBEDDING_DEPLOYMENT,
)

answer_generator = GroundedAnswerGenerator(
    client=openai_client,
    deployment=CHAT_DEPLOYMENT,
)

quality_evaluator = RagQualityEvaluator(
    client=openai_client,
    deployment=CHAT_DEPLOYMENT,
)


# --------------------------------------------------
# 4. Load evaluation dataset
# --------------------------------------------------

with DATASET_PATH.open(encoding="utf-8") as file:
    dataset = json.load(file)

cases = dataset["test_cases"]

assert cases, "Evaluation dataset is empty"

assert len({
    case["id"] for case in cases
}) == len(cases)

for case in cases:
    assert case["question"].strip()

    assert case["expected_behavior"] in {
        "answer",
        "abstain",
    }

    if case["expected_behavior"] == "answer":
        assert case["reference_answer"]
        assert case["source"]


# --------------------------------------------------
# 5. Execute RAG evaluation
# --------------------------------------------------

report = []

print("\n[AUTOMATED RAG EVALUATION]")

for case in cases:

    question = case["question"]

    should_answer = (
        case["expected_behavior"] == "answer"
    )

    print("\n" + "=" * 60)
    print("[TEST ID]", case["id"])
    print("[QUESTION]", question)

    # Retrieve authorized evidence.
    evidence = retrieval_service.retrieve(
        question=question,
        authorized_principals=AUTHORIZED_PRINCIPALS,
        top_k=5,
    )

    # Generate the answer and citations.
    answer = answer_generator.generate(
        question=question,
        evidence=evidence,
    )

    # Verify expected answer/abstention behavior.
    behavior_passed = (
        answer.has_sufficient_evidence == should_answer
    )

    # Evaluate faithfulness and citation support.
    quality = quality_evaluator.evaluate(
        question=question,
        answer=answer,
        evidence=evidence,
    )

    # --------------------------------------------------
    # Correctness evaluation using reusable judge
    # --------------------------------------------------

    if should_answer and answer.has_sufficient_evidence:

        correctness = judge_correctness(
            client=openai_client,
            deployment=CHAT_DEPLOYMENT,
            question=question,
            reference=case["reference_answer"],
            generated=answer.answer,
        )

        correct = correctness.correct

        print(
            "[CORRECTNESS JUDGE EXPLANATION]",
            correctness.explanation,
        )

    elif should_answer:
        # Expected an answer but RAG abstained.
        correct = False

    else:
        # The dataset explicitly expects abstention.
        correct = not answer.has_sufficient_evidence

    # --------------------------------------------------
    # Citation provenance validation
    # --------------------------------------------------

    source = case["source"]

    if should_answer and source:

        matching_citations = [
            citation
            for citation in answer.citations
            if (
                citation.document_id
                == source["document_id"]
                and citation.blob_version_id
                == source["blob_version_id"]
                and bool(
                    set(citation.page_numbers).intersection(
                        source["pages"]
                    )
                )
            )
        ]

        citation_valid = bool(matching_citations)

    else:
        citation_valid = not answer.citations

    # Abstention does not receive a faithfulness score.
    faithful = (
        quality.faithful
        if answer.has_sufficient_evidence
        else None
    )

    citation_support = (
        quality.citations_support_answer
        if answer.has_sufficient_evidence
        else None
    )

    # --------------------------------------------------
    # Overall evaluation decision
    # --------------------------------------------------

    passed = (
        behavior_passed
        and correct
        and citation_valid
        and (
            not should_answer
            or (
                faithful is True
                and citation_support is True
            )
        )
    )

    report.append({
        "test_id": case["id"],
        "behavior_passed": behavior_passed,
        "correct": correct,
        "faithful": faithful,
        "citation_support": citation_support,
        "citation_valid": citation_valid,
        "passed": passed,
    })

    print("[ANSWER]", answer.answer)
    print("[BEHAVIOR PASSED]", behavior_passed)
    print("[CORRECT]", correct)
    print("[FAITHFUL]", faithful)
    print("[CITATION SUPPORT]", citation_support)
    print("[CITATION VALID]", citation_valid)
    print("[TEST PASSED]", passed)


# --------------------------------------------------
# 6. Summary report
# --------------------------------------------------

total = len(report)

passed_count = sum(
    item["passed"]
    for item in report
)

print("\n[OVERALL RAG EVALUATION REPORT]")
print("[TOTAL CASES]", total)
print("[PASSED]", passed_count)
print("[FAILED]", total - passed_count)
print("[PASS RATE]", f"{passed_count / total:.2%}")

print("[RAG EVALUATION RUN COMPLETED]")
