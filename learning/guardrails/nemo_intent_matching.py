
import os
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig

from voiceforge.guardrails.input_gateway import process_user_message


# --------------------------------------------------
# 1. Load existing VoiceForge AI configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

ENDPOINT = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
CHAT_DEPLOYMENT = os.environ["VOICEFORGE_CHAT_DEPLOYMENT"]
EMBEDDING_DEPLOYMENT = os.environ["VOICEFORGE_EMBEDDING_DEPLOYMENT"]
API_KEY = os.environ["AZURE_OPENAI_API_KEY"]

COLANG_FILE = (
    PROJECT_ROOT
    / "learning"
    / "guardrails"
    / "insurance_intents.co"
)


# --------------------------------------------------
# 2. Define fallback conversation
# --------------------------------------------------

FALLBACK_COLANG = """
define user unknown insurance request
  "A request that does not match a configured insurance intent"

define bot respond unknown insurance request
  "I can help with insurance coverage and complaint support."

define flow
  user unknown insurance request
  bot respond unknown insurance request
"""


# --------------------------------------------------
# 3. Configure NeMo Guardrails
# --------------------------------------------------

def build_rails() -> LLMRails:

    colang_content = (
        COLANG_FILE.read_text(encoding="utf-8")
        + "\n"
        + FALLBACK_COLANG
    )

    config = RailsConfig.from_content(
        config={
            "colang_version": "1.0",

            "models": [
                {
                    "type": "main",
                    "engine": "openai",
                    "model": CHAT_DEPLOYMENT,
                    "parameters": {
                        "base_url": ENDPOINT,
                        "api_key": API_KEY,
                    },
                }
            ],

            "core": {
                "embedding_search_provider": {
                    "name": "default",
                    "parameters": {
                        "embedding_engine": "openai",
                        "embedding_model": EMBEDDING_DEPLOYMENT,

                        # These parameters are forwarded
                        # to the OpenAI embedding client.
                        "embedding_parameters": {
                            "base_url": ENDPOINT,
                            "api_key": API_KEY,
                        },
                    },
                }
            },

            "rails": {
                "dialog": {
                    "user_messages": {
                        "embeddings_only": True,
                        "embeddings_only_similarity_threshold": 0.65,
                        "embeddings_only_fallback_intent": (
                            "unknown insurance request"
                        ),
                    }
                }
            },
        },

        colang_content=colang_content,
    )

    return LLMRails(config)


# --------------------------------------------------
# 4. Execute through pre-LLM security gateway
# --------------------------------------------------

def main() -> None:

    print("Initializing NeMo Guardrails...")

    rails = build_rails()

    question = "I want to register a complaint"

    print("Testing Azure embedding-based intent matching...")

    def call_nemo(safe_text: str) -> str:

        response = rails.generate(
            messages=[
                {
                    "role": "user",
                    "content": safe_text,
                }
            ]
        )

        return response["content"]

    answer = process_user_message(
        message=question,
        downstream=call_nemo,
    )

    print("NeMo response:", answer)

    expected = (
        "I can help you register an insurance complaint."
    )

    assert answer == expected, (
        "NeMo did not return the expected complaint response. "
        "Check provider initialization and intent-matching logs."
    )

    print("Embedding-based intent test: PASSED")


if __name__ == "__main__":
    main()
