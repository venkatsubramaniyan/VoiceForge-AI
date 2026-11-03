
import os
from dataclasses import dataclass

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)

DEPLOYMENT = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]


@dataclass(frozen=True)
class QuestionPair:
    question_a: str
    question_b: str
    equivalent: bool


TEST_CASES = [
    QuestionPair(
        "What is the waiting period for hospitalization?",
        "How long must I wait before hospitalization is covered?",
        True,
    ),
    QuestionPair(
        "How do I submit a health insurance claim?",
        "What is the process for filing a health insurance claim?",
        True,
    ),
    QuestionPair(
        "Does my policy cover room rent?",
        "Is hospital room rent included in my policy?",
        True,
    ),
    QuestionPair(
        "What documents are needed for cashless hospitalization?",
        "Which documents must I provide for cashless treatment?",
        True,
    ),
    QuestionPair(
        "How can I check my claim status?",
        "Where can I track the progress of my insurance claim?",
        True,
    ),
    QuestionPair(
        "What is my hospitalization waiting period?",
        "What is my maternity waiting period?",
        False,
    ),
    QuestionPair(
        "Does my insurance policy cover room rent?",
        "Does my insurance policy exclude room rent?",
        False,
    ),
    QuestionPair(
        "Is dental treatment covered by my policy?",
        "Is dental treatment excluded by my policy?",
        False,
    ),
    QuestionPair(
        "What is the claim submission deadline?",
        "What is the claim settlement deadline?",
        False,
    ),
    QuestionPair(
        "Is treatment at a network hospital cashless?",
        "Is treatment at a non-network hospital cashless?",
        False,
    ),
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    vector_a = np.asarray(a, dtype=float)
    vector_b = np.asarray(b, dtype=float)

    return float(
        np.dot(vector_a, vector_b)
        / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    )


def evaluate_threshold(
    scores: list[float],
    threshold: float,
) -> None:
    tp = fp = tn = fn = 0

    for case, score in zip(TEST_CASES, scores):
        predicted_match = score >= threshold

        if predicted_match and case.equivalent:
            tp += 1
        elif predicted_match and not case.equivalent:
            fp += 1
        elif not predicted_match and not case.equivalent:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    print(f"\nThreshold: {threshold:.2f}")
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Precision: {precision:.1%}")
    print(f"Recall: {recall:.1%}")


def main() -> None:
    # Batch requests to avoid unnecessary API calls.
    questions = []

    for case in TEST_CASES:
        questions.extend([case.question_a, case.question_b])

    response = client.embeddings.create(
        model=DEPLOYMENT,
        input=questions,
    )

    embeddings = [
        item.embedding
        for item in sorted(response.data, key=lambda item: item.index)
    ]

    scores = []

    print("--- SEMANTIC SIMILARITY EVALUATION ---")

    for index, case in enumerate(TEST_CASES):
        score = cosine_similarity(
            embeddings[index * 2],
            embeddings[index * 2 + 1],
        )
        scores.append(score)

        label = "MATCH" if case.equivalent else "NO MATCH"

        print(
            f"{index + 1:02d}. "
            f"Similarity={score:.4f} | Expected={label}"
        )

    print("\n--- THRESHOLD COMPARISON ---")

    for threshold in (0.70, 0.75, 0.80, 0.85, 0.90):
        evaluate_threshold(scores, threshold)


if __name__ == "__main__":
    main()
