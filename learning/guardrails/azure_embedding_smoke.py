
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

endpoint = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
deployment = os.environ["VOICEFORGE_EMBEDDING_DEPLOYMENT"]
api_key = os.environ["AZURE_OPENAI_API_KEY"]

client = OpenAI(
    base_url=endpoint,
    api_key=api_key,
    timeout=30.0,
    max_retries=1,
)


def main() -> None:
    text = "I want to register an insurance claim complaint."

    response = client.embeddings.create(
        model=deployment,
        input=text,
    )

    vector = response.data[0].embedding

    assert len(vector) > 0

    print("Azure embedding request: PASSED")
    print("Embedding deployment:", deployment)
    print("Vector dimensions:", len(vector))
    print("Embedding API calls: 1")


if __name__ == "__main__":
    main()
