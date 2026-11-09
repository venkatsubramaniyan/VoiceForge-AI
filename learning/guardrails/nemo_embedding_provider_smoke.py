
import os
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails.embeddings.providers import init_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

endpoint = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
deployment = os.environ["VOICEFORGE_EMBEDDING_DEPLOYMENT"]
api_key = os.environ["AZURE_OPENAI_API_KEY"]


def main() -> None:
    provider = init_embedding_model(
        embedding_model=deployment,
        embedding_engine="openai",
        embedding_params={
            "base_url": endpoint,
            "api_key": api_key,
        },
    )

    vectors = provider.encode([
        "I want to register an insurance complaint."
    ])

    assert len(vectors) == 1
    assert len(vectors[0]) == 3072

    print("NeMo embedding provider: PASSED")
    print("Engine: openai")
    print("Deployment:", deployment)
    print("Vector dimensions:", len(vectors[0]))
    print("Generative LLM calls: 0")


if __name__ == "__main__":
    main()
