
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
deployment = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]

client = OpenAI(
    base_url=endpoint,
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)

questions = [
    "What is the waiting period for hospitalization?",
    "How long must I wait before hospitalization is covered?",
    "What is the waiting period for maternity coverage?",
]


def cosine_similarity(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    return float(
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main():
    response = client.embeddings.create(
        model=deployment,
        input=questions,
    )

    embeddings = [
        item.embedding
        for item in sorted(response.data, key=lambda item: item.index)
    ]

    print("Embedding dimensions:", len(embeddings[0]))
    print(f"A vs B: {cosine_similarity(embeddings[0], embeddings[1]):.4f}")
    print(f"A vs C: {cosine_similarity(embeddings[0], embeddings[2]):.4f}")


if __name__ == "__main__":
    main()
