
import os

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI

from voiceforge.rag.correctness import judge_correctness


OPENAI_ENDPOINT = os.getenv(
    "VOICEFORGE_OPENAI_ENDPOINT",
    "https://voiceforge-foundry-eastus-dev.openai.azure.com/openai/v1/",
)

DEPLOYMENT = os.getenv(
    "VOICEFORGE_CHAT_DEPLOYMENT",
    "gpt-5-mini",
)


TEST_CASES = [
    {
        "id": "REG-001",
        "name": "Correct answer",
        "question": "What is the reimbursement limit?",
        "reference": "The reimbursement limit is Rs. 40,000.",
        "generated": "The maximum reimbursement is Rs. 40,000.",
        "expected": True,
    },
    {
        "id": "REG-002",
        "name": "Correct additional information",
        "question": "What are the reimbursement conditions?",
        "reference": (
            "The reimbursement limit is Rs. 40,000 "
            "and the waiting period is 24 months."
        ),
        "generated": (
            "The reimbursement limit is Rs. 40,000 "
            "and the waiting period is 24 months. "
            "Applications can be submitted online."
        ),
        "expected": True,
    },
    {
        "id": "REG-003",
        "name": "Incorrect numerical amount",
        "question": "What is the reimbursement limit?",
        "reference": "The reimbursement limit is Rs. 40,000.",
        "generated": "The reimbursement limit is Rs. 90,000.",
        "expected": False,
    },
    {
        "id": "REG-004",
        "name": "Missing required condition",
        "question": "What are the reimbursement conditions?",
        "reference": (
            "The reimbursement limit is Rs. 40,000 "
            "and the waiting period is 24 months."
        ),
        "generated": (
            "The reimbursement limit is Rs. 40,000."
        ),
        "expected": False,
    },
    {
        "id": "REG-005",
        "name": "Contradictory condition",
        "question": "What are the reimbursement conditions?",
        "reference": (
            "The reimbursement limit is Rs. 40,000 "
            "and the waiting period is 24 months."
        ),
        "generated": (
            "The reimbursement limit is Rs. 40,000 "
            "and there is no waiting period."
        ),
        "expected": False,
    },
]


credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider,
)


print("\n[CORRECTNESS JUDGE REGRESSION TESTING]")

passed = 0

for case in TEST_CASES:
    result = judge_correctness(
        client=client,
        deployment=DEPLOYMENT,
        question=case["question"],
        reference=case["reference"],
        generated=case["generated"],
    )

    success = result.correct == case["expected"]

    print(f"\n[{case['id']}] {case['name']}")
    print("[EXPECTED]", case["expected"])
    print("[ACTUAL]", result.correct)
    print("[EXPLANATION]", result.explanation)
    print("[PASSED]", success)

    if success:
        passed += 1


total = len(TEST_CASES)

print("\n[REGRESSION TEST SUMMARY]")
print("[TOTAL]", total)
print("[PASSED]", passed)
print("[FAILED]", total - passed)

assert passed == total, "Correctness regression tests failed"

print("[CORRECTNESS REGRESSION VALIDATION PASSED]")
