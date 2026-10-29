
import gc
import os
import re
from datetime import datetime
from pathlib import Path

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# 1. Load project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from mem0 import Memory


# --------------------------------------------------
# 2. Azure OpenAI and Qdrant configuration
# --------------------------------------------------

endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
resource_endpoint = endpoint.split("/openai/")[0]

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
                "azure_endpoint": resource_endpoint,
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
                "azure_endpoint": resource_endpoint,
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


# --------------------------------------------------
# 3. Language extraction
# --------------------------------------------------

def extract_language(text):
    """
    Extract the active language from a memory.

    Supports the sentence patterns observed
    in our Tamil/Hindi experiments.
    """

    patterns = [
        r"conducted in (Tamil|Hindi)",
        r"communicating in (Tamil|Hindi)",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match:
            return match.group(1).capitalize()

    return None


# --------------------------------------------------
# 4. Retrieve customer memories
# --------------------------------------------------

print("[INITIALIZING MEM0]")

memory = Memory.from_config(config)

try:
    customer_id = "customer_101"

    response = memory.get_all(
        filters={"user_id": customer_id},
        top_k=20,
    )

    records = response["results"]

    print("\n[HISTORICAL MEMORIES RETRIEVED]", len(records))

    if not records:
        raise ValueError(
            f"No memories found for {customer_id}"
        )

    print("\n[ALL RETRIEVED MEMORIES]")

    for record in records:
        print({
            "memory": record["memory"],
            "created_at": record["created_at"],
        })

    # --------------------------------------------------
    # 5. Select latest memory FIRST
    # --------------------------------------------------

    latest_memory = max(
        records,
        key=lambda record: datetime.fromisoformat(
            record["created_at"]
        ),
    )

    print("\n[LATEST MEMORY]")
    print(latest_memory["memory"])

    print("\n[LATEST TIMESTAMP]")
    print(latest_memory["created_at"])

    # --------------------------------------------------
    # 6. Extract preference from latest memory
    # --------------------------------------------------

    current_language = extract_language(
        latest_memory["memory"]
    )

    if current_language is None:
        raise ValueError(
            "Cannot identify the language preference "
            "from the latest memory."
        )

    print("\n[CURRENT LANGUAGE]", current_language)

finally:
    # --------------------------------------------------
    # 7. Clean up Mem0 and Qdrant
    # --------------------------------------------------

    memory.close()
    memory.vector_store.client.close()

    del memory
    gc.collect()

    print("\n[MEM0 RESOURCES CLOSED]")


# --------------------------------------------------
# 8. Build compact LLM context
# --------------------------------------------------

customer_question = "What is my hospitalization coverage?"

# Fictional policy data for our experiment
sample_coverage = "INR 500,000"

system_message = (
    "You are an insurance customer support assistant.\n"
    f"Respond in {current_language}.\n"
    "Use only the provided verified policy information.\n"
    "Keep your answer short."
)

user_message = (
    f"Customer question: {customer_question}\n"
    f"Sample policy coverage: {sample_coverage}"
)

llm_context = {
    "preferred_language": current_language,
    "sample_coverage": sample_coverage,
}


# --------------------------------------------------
# 9. Display exact context sent to LLM
# --------------------------------------------------

print("\n[LLM CONTEXT]")
print(llm_context)

print("\n[EXACT SYSTEM MESSAGE SENT TO LLM]")
print(system_message)

print("\n[EXACT USER MESSAGE SENT TO LLM]")
print(user_message)


# --------------------------------------------------
# 10. Call Azure OpenAI
# --------------------------------------------------

credential = DefaultAzureCredential()

try:
    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    with OpenAI(
        base_url=endpoint,
        api_key=token_provider,
    ) as client:

        response = client.chat.completions.create(
            model=chat_model,
            messages=[
                {
                    "role": "system",
                    "content": system_message,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ],
        )

    print("\n[AZURE OPENAI RESPONSE]")
    print(response.choices[0].message.content)

finally:
    credential.close()
