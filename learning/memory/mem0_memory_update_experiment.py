
import gc
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# Reuse the same Azure OpenAI and Qdrant settings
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

print("[INITIALIZING MEM0]")
memory = Memory.from_config(config)

try:
    customer_id = "customer_101"

    # 1. Retrieve existing preference
    print("\n[BEFORE UPDATE]")
    before = memory.search(
        query="Customer's preferred communication language",
        filters={"user_id": customer_id},
    )
    print(before)

    # 2. Process changed preference
    print("\n[UPDATING CUSTOMER PREFERENCE]")
    result = memory.add(
    "I've changed my mind. From now on, please communicate "
    "with me in Tamil instead of Hindi.",
    user_id=customer_id,
     )
    print("[UPDATE RESULT]", result)

    # 3. Retrieve preference again
    print("\n[AFTER UPDATE]")
    after = memory.search(
        query="Customer's preferred communication language",
        filters={"user_id": customer_id},
    )
    print(after)

finally:
    print("\n[CLOSING RESOURCES]")
    memory.close()
    memory.vector_store.client.close()
    del memory
    gc.collect()
    print("[RESOURCES CLOSED]")
