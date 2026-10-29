
import gc
import os
from pathlib import Path

from dotenv import load_dotenv

# Load configuration before importing Mem0
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# ------------------------------------------
# 1. Azure OpenAI configuration
# ------------------------------------------

endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
endpoint = endpoint.split("/openai/")[0]

api_version = os.environ["MEM0_AZURE_OPENAI_API_VERSION"]
chat_model = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]
embedding_model = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
dimensions = int(os.environ["MEM0_EMBEDDING_DIMENSIONS"])

qdrant_path = (
    PROJECT_ROOT / os.environ["MEM0_QDRANT_PATH"]
).resolve()


# ------------------------------------------
# 2. Mem0 configuration
# ------------------------------------------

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
            "collection_name": os.environ[
                "MEM0_QDRANT_COLLECTION"
            ],
            "path": str(qdrant_path),
            "embedding_model_dims": dimensions,
        },
    },
    "history_db_path": str(
        qdrant_path.parent / "mem0_history.db"
    ),
}


# ------------------------------------------
# 3. Initialize Mem0
# ------------------------------------------

print("[INITIALIZING MEM0]")
memory = Memory.from_config(config)

try:
    # --------------------------------------
    # 4. Store preference for customer 102
    # --------------------------------------

    print("\n[ADDING CUSTOMER 102 MEMORY]")

    add_result = memory.add(
        "I prefer communicating in English.",
        user_id="customer_102",
    )

    print("[ADD RESULT]", add_result)

    # --------------------------------------
    # 5. Retrieve memories separately
    # --------------------------------------

    print("\n[RETRIEVING CUSTOMER MEMORIES]")

    customer_101 = memory.get_all(
        filters={"user_id": "customer_101"},
        top_k=20,
    )["results"]

    customer_102 = memory.get_all(
        filters={"user_id": "customer_102"},
        top_k=20,
    )["results"]

    print("[CUSTOMER 101 COUNT]", len(customer_101))
    print("[CUSTOMER 102 COUNT]", len(customer_102))

    # --------------------------------------
    # 6. Display retrieved memories
    # --------------------------------------

    print("\n[CUSTOMER 101 MEMORIES]")

    for record in customer_101:
        print(record["memory"])

    print("\n[CUSTOMER 102 MEMORIES]")

    for record in customer_102:
        print(record["memory"])

    # --------------------------------------
    # 7. Verify isolation
    # --------------------------------------

    assert len(customer_101) == 3, (
        "Customer 101's existing memories changed"
    )

    assert len(customer_102) >= 1, (
        "Customer 102 has no stored memories"
    )

    assert all(
        record["user_id"] == "customer_101"
        for record in customer_101
    ), "Customer 101 received another customer's memory"

    assert all(
        record["user_id"] == "customer_102"
        for record in customer_102
    ), "Customer 102 received another customer's memory"

    assert any(
        "English" in record["memory"]
        for record in customer_102
    ), "Customer 102's English preference is missing"

    print("\n[TEST PASSED] Two-customer memory isolation")

finally:
    # --------------------------------------
    # 8. Clean resource shutdown
    # --------------------------------------

    print("\n[CLOSING RESOURCES]")

    memory.close()
    memory.vector_store.client.close()

    del memory
    gc.collect()

    print("[RESOURCES CLOSED]")
