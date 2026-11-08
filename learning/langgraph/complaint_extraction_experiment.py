
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI


load_dotenv()


class ComplaintDetails(BaseModel):
    claim_id: str = Field(
        description=(
            "Exact claim ID explicitly provided by the "
            "customer. Empty string if not provided."
        )
    )

    description: str = Field(
        description=(
            "Brief factual description of the complaint. "
            "Do not invent information."
        )
    )


def create_client():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    return OpenAI(
        base_url=os.environ["VOICEFORGE_OPENAI_ENDPOINT"],
        api_key=token_provider,
    )


def extract_complaint(
    client: OpenAI,
    question: str,
) -> ComplaintDetails:
    response = client.responses.parse(
        model=os.environ["VOICEFORGE_CHAT_DEPLOYMENT"],
        input=[
            {
                "role": "system",
                "content": (
                    "You extract insurance complaint details. "
                    "Return the exact claim ID only when "
                    "explicitly stated in the customer message. "
                    "Never invent a claim ID or missing facts. "
                    "If no claim ID is present, return an "
                    "empty string for claim_id. "
                    "Summarize only the complaint facts."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        text_format=ComplaintDetails,
    )

    if response.output_parsed is None:
        raise RuntimeError(
            "Complaint extraction failed"
        )

    return response.output_parsed


def validate_complaint(details: ComplaintDetails) -> list[str]:
    missing_fields = []

    if not details.claim_id.strip():
        missing_fields.append("claim_id")

    if not details.description.strip():
        missing_fields.append("description")

    return missing_fields


def main():
    client = create_client()

    questions = [
        (
            "My claim CLM-2026-1045 has been delayed "
            "for 20 days. I want to raise a complaint."
        ),
        (
            "My insurance claim has been delayed. "
            "I want to raise a complaint."
        ),
    ]

    for index, question in enumerate(questions, start=1):
        print(f"\n--- TEST {index} ---")
        print("Customer:", question)

        details = extract_complaint(client, question)

        print("Claim ID:", details.claim_id)
        print("Description:", details.description)

        missing = validate_complaint(details)

        if missing:
            print("Validation: INCOMPLETE")
            print("Missing fields:", missing)
        else:
            print("Validation: COMPLETE")

        if index == 1:
            assert details.claim_id == "CLM-2026-1045"
            assert not missing

        if index == 2:
            assert details.claim_id == ""
            assert "claim_id" in missing

    print("\nCOMPLAINT EXTRACTION: PASSED")


if __name__ == "__main__":
    main()
