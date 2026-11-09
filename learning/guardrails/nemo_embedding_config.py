
import os
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails import RailsConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

endpoint = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
chat_deployment = os.environ["VOICEFORGE_CHAT_DEPLOYMENT"]
embedding_deployment = os.environ["VOICEFORGE_EMBEDDING_DEPLOYMENT"]
api_key = os.environ["AZURE_OPENAI_API_KEY"]

config = RailsConfig.from_content(
    config={
        "colang_version": "1.0",
        "models": [
            {
                "type": "main",
                "engine": "openai",
                "model": chat_deployment,
                "api_key_env_var": "AZURE_OPENAI_API_KEY",
                "parameters": {
                    "base_url": endpoint,
                },
            }
        ],
        "core": {
            "embedding_search_provider": {
                "name": "default",
                "parameters": {
                    "embedding_engine": "openai",
                    "embedding_model": embedding_deployment,
                    "base_url": endpoint,
                    "api_key": api_key,
                },
            }
        },
        "rails": {
            "dialog": {
                "user_messages": {
                    "embeddings_only": True,
                }
            }
        },
    }
)

assert config.rails.dialog.user_messages.embeddings_only

print("NeMo embedding configuration: PASSED")
print("Embedding engine: openai")
print("Embedding deployment:", embedding_deployment)
print("Embeddings-only matching: ENABLED")
print("Azure endpoint and credentials: CONFIGURED")
print("No API requests made")
