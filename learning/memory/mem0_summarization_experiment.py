
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import AzureOpenAI

from voiceforge.memory.azure import AzureMemoryModel
from voiceforge.memory.config import MemorySettings
from voiceforge.memory.models import CustomerIdentity
from voiceforge.memory.runtime import project_root
from voiceforge.memory.service import TokenBudget
from voiceforge.memory.summary import (
    ConversationSession,
    ConversationSummaries,
)


# 1. Existing project configuration
settings = MemorySettings.from_env(project_root())
budget = TokenBudget(settings.token_encoding)


# 2. Test-only limits
TEST_HISTORY_TOKENS = 260
TEST_SUMMARY_TOKENS = 100
TEST_RECENT_TURNS = 2


# 3. Fictional insurance conversation
conversation = [
    (
        "user",
        "I submitted a hospitalization claim last week. "
        "The insurer acknowledged receiving the claim, "
        "but I have not received a decision. "
        "I want to understand how to follow up.",
    ),
    (
        "assistant",
        "You can contact the claims department and ask "
        "whether the documents were received, whether "
        "anything is missing, and when a decision is expected. "
        "I cannot verify the actual claim status.",
    ),
    (
        "user",
        "I submitted the claim form, hospital bills, "
        "and discharge summary. I received an acknowledgment "
        "seven days ago. I still do not have an update.",
    ),
    (
        "assistant",
        "You can send a written follow-up asking the insurer "
        "to confirm the documents received and explain "
        "whether additional information is required. "
        "Keep a copy of the acknowledgment.",
    ),
    (
        "user",
        "If the insurer does not respond, I would like "
        "to understand the formal grievance process. "
        "I also want to know whether an insurance "
        "ombudsman can help.",
    ),
    (
        "assistant",
        "A formal complaint records the unresolved issue "
        "with the insurer. An ombudsman may offer an "
        "external review, subject to applicable rules. "
        "The exact procedure depends on the jurisdiction.",
    ),
    (
        "user",
        "My main concern is the delayed hospitalization "
        "claim. Please remember that the claim form, "
        "hospital bills, and discharge summary were "
        "submitted, according to my earlier statement. "
        "I need guidance on following up.",
    ),
    (
        "assistant",
        "I understand. You reported submitting those "
        "documents and receiving an acknowledgment. "
        "The current claim status remains unverified. "
        "A written follow-up would be a reasonable next step.",
    ),

    # New turns for incremental summarization
    (
        "user",
        "I have decided to send a written follow-up "
        "to the claims department tomorrow. "
        "I want to request a written response.",
    ),
    (
        "assistant",
        "You can mention the acknowledgment, "
        "list the submitted documents, and ask "
        "for the expected decision date.",
    ),
    (
        "user",
        "If there is still no response, I plan to "
        "raise a formal grievance with the insurer. "
        "I have not filed that grievance yet.",
    ),
    (
        "assistant",
        "Understood. You plan to escalate if necessary. "
        "No grievance has been filed during this conversation.",
    ),
    (
        "user",
        "Please remember that I have only planned "
        "the follow-up and grievance. "
        "Neither action has been completed.",
    ),
    (
        "assistant",
        "I understand. The follow-up and grievance "
        "remain planned actions, not completed actions. "
        "Your actual claim status is still unverified.",
    ),
]


# 4. Fictional identity, with no memory persistence
identity = CustomerIdentity(
    tenant_id="summarization_test_tenant",
    customer_id="summarization_test_customer",
    principals=(),
    memory_consent=False,
)

session = ConversationSession(
    identity=identity,
    session_id="incremental-summary-test",
)


# 5. Azure OpenAI connection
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

        summaries = ConversationSummaries(
            model,
            budget,
            TEST_HISTORY_TOKENS,
            TEST_SUMMARY_TOKENS,
            TEST_RECENT_TURNS,
            settings.max_turn_tokens,
        )

        print("[STARTING INCREMENTAL SUMMARIZATION TEST]")
        print("[HISTORY BUDGET]", TEST_HISTORY_TOKENS)

        # 6. Process all turns
        for index, (role, text) in enumerate(
            conversation, start=1
        ):
            calls_before = len([
                m for m in model.measurements
                if m.operation == "summary"
            ])

            summaries.append(session, role, text)
            summaries.compact(session)

            calls_after = len([
                m for m in model.measurements
                if m.operation == "summary"
            ])

            if calls_after > calls_before:
                print(f"\n[SUMMARY TRIGGERED AT TURN {index}]")
                print("[SUMMARY AT THIS STAGE]")
                print(session.summary)
                print()

            tokens = budget.json_count(
                summaries.payload(session)
            )

            print(
                f"[TURN {index}] Context tokens: {tokens}"
            )

        # 7. Inspect final summary
        print("\n[FINAL INCREMENTAL SUMMARY]")
        print(session.summary or "No summary generated")

        print("\n[RECENT TURNS RETAINED]")
        for turn in session.turns():
            print(f"{turn.role}: {turn.content}")

        final_tokens = budget.json_count(
            summaries.payload(session)
        )

        print("\n[FINAL CONTEXT TOKENS]")
        print(final_tokens)

        # 8. Model measurements
        summary_operations = [
            m for m in model.measurements
            if m.operation == "summary"
        ]

        print("\n[TOTAL SUMMARY OPERATIONS]")
        print(len(summary_operations))

        for measurement in summary_operations:
            print(measurement)

        # 9. Core verification
        assert len(summary_operations) >= 2, (
            "Expected at least two summarization calls"
        )

        assert session.summary, (
            "Final summary is missing"
        )

        assert final_tokens <= TEST_HISTORY_TOKENS, (
            "Context exceeds configured test budget"
        )

        assert session.turns(), (
            "Recent conversation turns are missing"
        )

        print("\n[TEST PASSED] Incremental summarization executed")

        print(
            "[MANUAL REVIEW REQUIRED] "
            "Verify facts, planned actions, and historical status"
        )

finally:
    credential.close()
