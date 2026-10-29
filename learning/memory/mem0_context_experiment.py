
import gc
import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# Reuse existing Azure OpenAI configuration
endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].split("/openai/")[0]
api_version = os.environ["MEM0_AZURE_OPENAI_API_VERSION"]
chat_model = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]
embedding_model = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
dimensions = int(os.environ["MEM0_EMBEDDING_DIMENSIONS"])

qdrant_path = (
    PROJECT_ROOT / os.environ["MEM0_QDRANT_PATH"]
).resolve()

config = {
    "llm": {
        "provider": "azure_openai",
        "config": {
            "model": chat_model,
            "is_reasoning_model": True,
            "azure_kwargs": {
                "azure_deployment": chat_model,
                "azure_endpoint": endpoint,
                "api_version": api_version,
            },
        },
    },
    "embedder": {
        "provider": "azure_openai",
        "config": {
            "model": embedding_model,
            "embedding_dims": dimensions,
            "azure_kwargs": {
                "azure_deployment": embedding_model,
                "azure_endpoint": endpoint,
                "api_version": api_version,
            },
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": os.environ["MEM0_QDRANT_COLLECTION"],
            "path": str(qdrant_path),
            "embedding_model_dims": dimensions,
        },
    },
    "history_db_path": str(
        qdrant_path.parent / "mem0_history.db"
    ),
}


def get_language_preference(text):
    """Recognize a language preference in this experiment."""
    match = re.search(
        r"prefer(?:s)? communicating in (Hindi|Tamil)",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).capitalize()

    return None


print("[INITIALIZING MEM0]")
memory = Memory.from_config(config)

try:
    # 1. Retrieve actual customer memories
    customer_id = "customer_101"

    response = memory.get_all(
        filters={"user_id": customer_id},
        top_k=20,
    )

    memories = response["results"]

    print("[MEMORIES RETRIEVED]", len(memories))

    # 2. Identify language preference memories
    preferences = []

    for item in memories:
        language = get_language_preference(item["memory"])

        if language:
            preferences.append({
                "language": language,
                "recorded_at": item["created_at"],
            })

    # 3. Select latest recorded preference
    if preferences:
        latest = max(
            preferences,
            key=lambda item: datetime.fromisoformat(
                item["recorded_at"]
            ),
        )
        current_language = latest["language"]
    else:
        current_language = None

    # 4. Construct compact LLM context
    llm_context = {
        "preferred_language": current_language
    }

    print("[PREFERENCES FOUND]", len(preferences))
    print("[CURRENT PREFERENCE]", current_language)
    print("[LLM CONTEXT]", llm_context)

    # 5. Verify we don't pass historical memories
    assert current_language == "Hindi"
    assert "Tamil" not in str(llm_context)

    print("[TEST PASSED] Compact context contains only Hindi")

finally:
    memory.close()
    memory.vector_store.client.close()
    del memory
    gc.collect()
    print("[RESOURCES CLOSED]")
