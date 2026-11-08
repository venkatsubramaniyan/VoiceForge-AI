
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI


load_dotenv()


class ExecutionPlan(BaseModel):
    requires_policy_agent: bool = Field(
        description=(
            "True when the customer asks about insurance "
            "policy benefits, coverage or exclusions."
        )
    )

    requires_support_agent: bool = Field(
        description=(
            "True when the customer requests support, "
            "complaint handling or ticket creation."
        )
    )

    reasoning_summary: str = Field(
        description="Brief explanation of routing decisions."
    )


def main():
    endpoint = os.environ["VOICEFORGE_OPENAI_ENDPOINT"]
    deployment = os.environ["VOICEFORGE_CHAT_DEPLOYMENT"]

    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    client = OpenAI(
        base_url=endpoint,
        api_key=token_provider,
    )

    question = (
        "What are my hospitalization benefits? "
        "Also, I want to raise a complaint about "
        "my delayed claim."
    )

    print("\n--- CUSTOMER REQUEST ---")
    print(question)

    response = client.responses.parse(
        model=deployment,
        input=[
            {
                "role": "system",
                "content": (
                    "You are a routing supervisor for an "
                    "insurance customer-support assistant. "
                    "Identify all required specialized agents. "
                    "A request may require more than one agent. "
                    "Do not answer the policy question or "
                    "perform any business operation. "
                    "Return only the structured execution plan."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        text_format=ExecutionPlan,
    )

    plan = response.output_parsed

    if plan is None:
        raise RuntimeError(
            "LLM did not return a valid execution plan"
        )

    print("\n--- SUPERVISOR PLAN ---")
    print(
        "Policy Agent:",
        plan.requires_policy_agent,
    )
    print(
        "Support Agent:",
        plan.requires_support_agent,
    )
    print(
        "Reasoning:",
        plan.reasoning_summary,
    )

    assert plan.requires_policy_agent
    assert plan.requires_support_agent

    print("\nLLM SUPERVISOR PLANNING: PASSED")


if __name__ == "__main__":
    main()
