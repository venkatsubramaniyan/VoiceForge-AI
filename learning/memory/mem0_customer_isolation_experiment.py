
import gc
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# Azure OpenAI configuration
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
    # Customer 101: existing memories
    customer_101 = memory.get_all(
        filters={"user_id": "customer_101"},
        top_k=20,
    )["results"]

    # Customer 102: should have no memories
    customer_102 = memory.get_all(
        filters={"user_id": "customer_102"},
        top_k=20,
    )["results"]

    print("[CUSTOMER 101 MEMORY COUNT]", len(customer_101))
    print("[CUSTOMER 102 MEMORY COUNT]", len(customer_102))

    assert len(customer_101) == 3, (
        "Expected three memories for customer 101"
    )

    assert len(customer_102) == 0, (
        "Customer 102 unexpectedly received memories"
    )

    print("[TEST PASSED] Customer memory filters are isolated")

finally:
    memory.close()
    memory.vector_store.client.close()
    del memory
    gc.collect()

    print("[RESOURCES CLOSED]")
