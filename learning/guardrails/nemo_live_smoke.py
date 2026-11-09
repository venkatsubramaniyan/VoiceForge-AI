
import os
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig

from voiceforge.guardrails.input_gateway import process_user_message


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

endpoint = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
deployment = os.environ["VOICEFORGE_CHAT_DEPLOYMENT"]

config = RailsConfig.from_content(
    config={
        "colang_version": "1.0",
        "models": [
            {
                "type": "main",
                "engine": "openai",
                "model": deployment,
                "api_key_env_var": "AZURE_OPENAI_API_KEY",
                "parameters": {
                    "base_url": endpoint,
                },
            }
        ],
    }
)

rails = LLMRails(config)


def call_nemo(message: str) -> str:
    response = rails.generate(
        messages=[
            {
                "role": "user",
                "content": message,
            }
        ]
    )
    return response["content"]


def main() -> None:
    question = "What is an insurance premium? Answer in one sentence."

    print("Calling NeMo through the Python input gateway...")

    response = process_user_message(
        message=question,
        downstream=call_nemo,
    )

    print("NeMo response:", response)


if __name__ == "__main__":
    main()
