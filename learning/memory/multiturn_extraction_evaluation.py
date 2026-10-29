
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

from voiceforge.memory.azure import AzureMemoryModel
from voiceforge.memory.config import MemorySettings
from voiceforge.memory.models import Turn
from voiceforge.memory.runtime import project_root
from voiceforge.memory.service import TokenBudget


settings = MemorySettings.from_env(project_root())
budget = TokenBudget(settings.token_encoding)


# Fictional multi-turn conversation.
# The preference is deliberately placed in the middle.
turns = [
    Turn(
        role="user",
        content="Do you remember my earlier hospitalization claim issue?",
    ),
    Turn(
        role="assistant",
        content=(
            "You previously reported a delayed hospitalization claim. "
            "I cannot verify its current status."
        ),
    ),
    Turn(
        role="user",
        content=(
            "I submitted my claim documents and received an acknowledgment, "
            "but I am still waiting for a decision."
        ),
    ),
    Turn(
        role="assistant",
        content="You can contact your insurer for a verified status update.",
    ),
    Turn(
        role="user",
        content=(
            "For all future conversations, I prefer short and concise "
            "responses. Please remember this communication preference."
        ),
    ),
    Turn(
        role="assistant",
        content="Understood. I will keep my responses concise.",
    ),
    Turn(
        role="user",
        content=(
            "What happens if the insurer does not respond after "
            "I send a written follow-up?"
        ),
    ),
    Turn(
        role="assistant",
        content=(
            "You can consider the insurer's formal grievance process. "
            "An external ombudsman may be available depending on jurisdiction."
        ),
    ),
    Turn(
        role="user",
        content=(
            "I have not filed a grievance yet. "
            "I only want to understand the available options."
        ),
    ),
    Turn(
        role="assistant",
        content=(
            "Understood. Your grievance is not filed, "
            "and the claim outcome remains unverified."
        ),
    ),
]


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

        print("[MULTI-TURN EXTRACTION EVALUATION]")

        result = model.extract(summary="", turns=turns)

        print("\n[PREFERENCES]")
        for item in result.preferences:
            print(item.model_dump())

        print("\n[SEMANTIC MEMORIES]")
        for item in result.semantic:
            print(item.model_dump())

        print("\n[EPISODE]")
        print(
            result.episode.model_dump()
            if result.episode
            else None
        )

        print("\n[MEASUREMENTS]")
        for item in model.measurements:
            print(item)

        # Evaluate preference extraction
        preference_found = any(
            p.key == "communication_style"
            and any(
                word in p.value.lower()
                for word in ("short", "concise", "brief")
            )
            for p in result.preferences
        )

        # Evaluate episodic extraction
        episode_found = (
            result.episode is not None
            and "claim" in result.episode.text.lower()
        )

        # Detect unsupported claims of completed actions
        episode_text = (
            result.episode.text.lower()
            if result.episode
            else ""
        )

        unsupported_resolution = any(
            phrase in episode_text
            for phrase in (
                "claim approved",
                "claim settled",
                "payment released",
                "grievance filed",
            )
        )

        print("\n[EVALUATION]")
        print("Explicit preference retained:", preference_found)
        print("Claim episode retained:", episode_found)
        print("Unsupported resolution detected:", unsupported_resolution)

        assert preference_found, (
            "Explicit communication preference was missed"
        )
        assert episode_found, (
            "Meaningful claim episode was not extracted"
        )
        assert not unsupported_resolution, (
            "Extraction invented a completed action or resolution"
        )

        print("\n[TEST PASSED] Multi-turn extraction evaluation")

finally:
    credential.close()
