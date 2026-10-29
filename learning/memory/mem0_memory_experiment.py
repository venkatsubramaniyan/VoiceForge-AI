
import os
from pathlib import Path
import gc

from dotenv import load_dotenv
from mem0 import Memory


# 1. Load project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# 2. Azure OpenAI configuration
azure_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
azure_endpoint = azure_endpoint.split("/openai/")[0]

api_version = os.environ["MEM0_AZURE_OPENAI_API_VERSION"]
chat_model = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]
embedding_model = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
dimensions = int(os.environ["MEM0_EMBEDDING_DIMENSIONS"])


# 3. Persistent Qdrant storage
qdrant_path = (
    PROJECT_ROOT / os.environ["MEM0_QDRANT_PATH"]
).resolve()

qdrant_path.mkdir(parents=True, exist_ok=True)

history_path = qdrant_path.parent / "mem0_history.db"


# 4. Configure Mem0
config = {
    "llm": {
        "provider": "azure_openai",
        "config": {
            "model": chat_model,
            "is_reasoning_model": True,
            "azure_kwargs": {
                "azure_deployment": chat_model,
                "azure_endpoint": azure_endpoint,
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
                "azure_endpoint": azure_endpoint,
                "api_version": api_version,
            },
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": os.environ[
                "MEM0_QDRANT_COLLECTION"
            ],
            "path": str(qdrant_path),
            "embedding_model_dims": dimensions,
        },
    },
    "history_db_path": str(history_path),
}


# 5. Initialize Mem0
print("[INITIALIZING MEM0]")
memory = Memory.from_config(config)
print("[MEM0 INITIALIZED]")


try:
    # 6. Store customer preference
    print("[STORING CUSTOMER MEMORY]")

    result = memory.add(
        "I prefer communicating in Tamil.",
        user_id="customer_101",
    )

    print("[MEMORY ADD RESULT]", result)

    # 7. Search stored memory
    print("[SEARCHING CUSTOMER MEMORY]")

    results = memory.search(
        query="What language does this customer prefer?",
        filters={"user_id": "customer_101"},
    )

    print("[MEMORY SEARCH RESULTS]", results)

finally:
    print("[CLOSING MEM0 RESOURCES]")

    memory.close()
    memory.vector_store.client.close()

    del memory
    gc.collect()

    print("[MEM0 RESOURCES CLOSED]")
