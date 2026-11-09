
import os
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails import RailsConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

endpoint = os.getenv("VOICEFORGE_OPENAI_ENDPOINT")
deployment = os.getenv("VOICEFORGE_CHAT_DEPLOYMENT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")

if not all((endpoint, deployment, api_key)):
    raise RuntimeError("Required Azure OpenAI settings are missing")

if not endpoint.rstrip("/").endswith("/openai/v1"):
    raise RuntimeError("Expected an Azure OpenAI v1 endpoint")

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

print("NeMo configuration loaded: PASSED")
print("Model engine:", config.models[0].engine)
print("Model deployment:", config.models[0].model)
print("Azure endpoint configured: YES")
print("Authentication configured: YES")
print("No LLM request was made")
