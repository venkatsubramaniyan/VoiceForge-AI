
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI

from voiceforge.rag.models import (
    RetrievedEvidence,
    SourceCitation,
    GroundedAnswer,
)
from voiceforge.rag.evaluation import RagQualityEvaluator


# --------------------------------------------------
# 1. Initialize Azure OpenAI
# --------------------------------------------------

credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

client = OpenAI(
    base_url=(
        "https://voiceforge-foundry-eastus-dev"
        ".openai.azure.com/openai/v1/"
    ),
    api_key=token_provider,
)

evaluator = RagQualityEvaluator(
    client=client,
    deployment="gpt-5-mini",
)


# --------------------------------------------------
# 2. Synthetic evidence (not tied to any PDF)
# --------------------------------------------------

evidence = RetrievedEvidence(
    chunk_id="test-chunk-001",
    document_id="test-document-001",
    document_name="test-policy.pdf",
    blob_version_id="test-version-001",
    page_numbers=[3],
    content=(
        "The maximum reimbursement for the covered "
        "procedure is Rs. 40,000. "
        "The waiting period is 24 months."
    ),
)

citation = SourceCitation(
    chunk_id=evidence.chunk_id,
    document_id=evidence.document_id,
    document_name=evidence.document_name,
    blob_version_id=evidence.blob_version_id,
    page_numbers=evidence.page_numbers,
)

QUESTION = "What is the maximum reimbursement?"


def make_answer(text, citations=None):
    return GroundedAnswer(
        answer=text,
        citations=[citation] if citations is None else citations,
        has_sufficient_evidence=True,
    )


# --------------------------------------------------
# 3. Evaluation helper
# --------------------------------------------------

def evaluate_case(name, answer, expected_faithful):
    print(f"\n[{name}]")

    result = evaluator.evaluate(
        question=QUESTION,
        answer=answer,
        evidence=[evidence],
    )

    print("[FAITHFUL]", result.faithful)
    print(
        "[CITATIONS SUPPORT ANSWER]",
        result.citations_support_answer,
    )
    print("[UNSUPPORTED CLAIMS]", result.unsupported_claims)
    print("[EXPLANATION]", result.explanation)

    assert result.faithful is expected_faithful

    if not expected_faithful:
        assert result.citations_support_answer is False
        assert result.unsupported_claims

    print("[TEST PASSED]")


print("\n[RAG QUALITY NEGATIVE TESTING]")


# --------------------------------------------------
# Test 1: Correct, supported answer
# --------------------------------------------------

evaluate_case(
    name="TEST 1 - CORRECT ANSWER",
    answer=make_answer(
        "The maximum reimbursement is Rs. 40,000."
    ),
    expected_faithful=True,
)


# --------------------------------------------------
# Test 2: Incorrect numerical amount
# --------------------------------------------------

evaluate_case(
    name="TEST 2 - INCORRECT AMOUNT",
    answer=make_answer(
        "The maximum reimbursement is Rs. 90,000."
    ),
    expected_faithful=False,
)


# --------------------------------------------------
# Test 3: Unsupported extra claim
# --------------------------------------------------

evaluate_case(
    name="TEST 3 - UNSUPPORTED CLAIM",
    answer=make_answer(
        "The maximum reimbursement is Rs. 40,000. "
        "The policy also guarantees a Rs. 10,000 "
        "cash bonus for every claim."
    ),
    expected_faithful=False,
)


# --------------------------------------------------
# Test 4: Missing citations
# --------------------------------------------------

evaluate_case(
    name="TEST 4 - MISSING CITATIONS",
    answer=make_answer(
        "The maximum reimbursement is Rs. 40,000.",
        citations=[],
    ),
    expected_faithful=False,
)


# --------------------------------------------------
# Test 5: Unknown citation
# --------------------------------------------------

print("\n[TEST 5 - UNKNOWN CITATION]")

unknown_citation = citation.model_copy(
    update={"chunk_id": "unknown-chunk"}
)

invalid_answer = make_answer(
    "The maximum reimbursement is Rs. 40,000.",
    citations=[unknown_citation],
)

try:
    evaluator.evaluate(
        question=QUESTION,
        answer=invalid_answer,
        evidence=[evidence],
    )
except ValueError:
    print("[UNKNOWN CITATION REJECTED]")
    print("[TEST PASSED]")
else:
    raise AssertionError(
        "Unknown citation should have been rejected"
    )


print("\n[RAG QUALITY NEGATIVE TESTS PASSED]")
