
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import AzureOpenAI

from voiceforge.memory.azure import AzureMemoryModel
from voiceforge.memory.config import MemorySettings
from voiceforge.memory.models import Turn
from voiceforge.memory.runtime import project_root
from voiceforge.memory.service import TokenBudget


# 1. Load existing configuration
settings = MemorySettings.from_env(project_root())
budget = TokenBudget(settings.token_encoding)


# 2. Controlled conversation
turns = [
    Turn(
        role="user",
        content=(
            "I prefer short and concise responses. "
            "Please remember this preference for future conversations. "
            "I am still waiting for an update on my hospitalization claim."
        ),
    ),
    Turn(
        role="assistant",
        content=(
            "Understood. You prefer concise responses. "
            "I cannot verify your current claim status."
        ),
    ),
]


# 3. Connect to Azure OpenAI
credential = DefaultAzureCredential()

try:
    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    endpoint = settings.endpoint.split("/openai/")[0]

    with AzureOpenAI(
        azure_endpoint=endpoint,
        api_version=settings.api_version,
        azure_ad_token_provider=token_provider,
        timeout=settings.timeout_seconds,
        max_retries=0,
    ) as client:

        model = AzureMemoryModel(
            client,
            settings.chat_deployment,
            settings.output_tokens,
            budget,
            settings.context_tokens,
        )

        print("[STARTING PREFERENCE EXTRACTION TEST]")

        # 4. Invoke the real extractor
        result = model.extract(
            summary="",
            turns=turns,
        )

        # 5. Inspect the structured output
        print("\n[EXTRACTED PREFERENCES]")
        for preference in result.preferences:
            print(preference.model_dump())

        print("\n[EXTRACTED SEMANTIC MEMORIES]")
        for memory in result.semantic:
            print(memory.model_dump())

        print("\n[EXTRACTED EPISODE]")
        print(
            result.episode.model_dump()
            if result.episode
            else None
        )

        print("\n[MODEL MEASUREMENTS]")
        for measurement in model.measurements:
            print(measurement)

        # 6. Verify the expected preference
        matches = [
            p for p in result.preferences
            if p.key == "communication_style"
            and any(
                word in p.value.lower()
                for word in ("concise", "short", "brief")
            )
        ]

        assert matches, (
            "Explicit concise communication preference "
            "was not extracted"
        )

        print("\n[TEST PASSED]")
        print("Explicit communication preference extracted.")

finally:
    credential.close()
