
import gc
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# ------------------------------------------
# 1. Configure Mem0
# ------------------------------------------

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
# 2. Initialize Mem0
# ------------------------------------------

print("[INITIALIZING MEM0]")
memory = Memory.from_config(config)

try:
    # --------------------------------------
    # 3. Retrieve memories before deletion
    # --------------------------------------

    customer_101_before = memory.get_all(
        filters={"user_id": "customer_101"},
        top_k=20,
    )["results"]

    customer_102_before = memory.get_all(
        filters={"user_id": "customer_102"},
        top_k=20,
    )["results"]

    print("[CUSTOMER 101 BEFORE]", len(customer_101_before))
    print("[CUSTOMER 102 BEFORE]", len(customer_102_before))

    # Identify the English preference to delete
    matching_memories = [
        record
        for record in customer_102_before
        if "english" in record["memory"].lower()
    ]

    if len(matching_memories) != 1:
        raise ValueError(
            "Expected exactly one English preference "
            "for customer_102; deletion cancelled."
        )

    target = matching_memories[0]
    target_id = target["id"]

    print("\n[MEMORY SELECTED FOR DELETION]")
    print("[CUSTOMER]", target["user_id"])
    print("[MEMORY ID]", target_id)
    print("[MEMORY]", target["memory"])

    # --------------------------------------
    # 4. Delete only the selected memory
    # --------------------------------------

    print("\n[DELETING MEMORY]")

    delete_result = memory.delete(memory_id=target_id)

    print("[DELETE RESULT]", delete_result)

    # --------------------------------------
    # 5. Retrieve memories after deletion
    # --------------------------------------

    customer_101_after = memory.get_all(
        filters={"user_id": "customer_101"},
        top_k=20,
    )["results"]

    customer_102_after = memory.get_all(
        filters={"user_id": "customer_102"},
        top_k=20,
    )["results"]

    print("\n[CUSTOMER 101 AFTER]", len(customer_101_after))
    print("[CUSTOMER 102 AFTER]", len(customer_102_after))

    # --------------------------------------
    # 6. Verify deletion and isolation
    # --------------------------------------

    before_ids_101 = {
        record["id"] for record in customer_101_before
    }

    after_ids_101 = {
        record["id"] for record in customer_101_after
    }

    after_ids_102 = {
        record["id"] for record in customer_102_after
    }

    assert target_id not in after_ids_102, (
        "Deleted memory is still retrievable"
    )

    assert before_ids_101 == after_ids_101, (
        "Customer 101's memories changed"
    )

    assert len(customer_102_after) == (
        len(customer_102_before) - 1
    ), "Unexpected customer 102 memory count"

    print("\n[TEST PASSED] Target memory deleted")
    print("[TEST PASSED] Customer 101 memories unchanged")

finally:
    # --------------------------------------
    # 7. Clean resource shutdown
    # --------------------------------------

    print("\n[CLOSING RESOURCES]")

    memory.close()
    memory.vector_store.client.close()

    del memory
    gc.collect()

    print("[RESOURCES CLOSED]")
