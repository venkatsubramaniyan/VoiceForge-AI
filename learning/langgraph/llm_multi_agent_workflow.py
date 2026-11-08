
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI

from langgraph.graph import START, END, StateGraph


load_dotenv()


class ExecutionPlan(BaseModel):
    requires_policy_agent: bool = Field(
        description="Whether policy information is requested."
    )
    requires_support_agent: bool = Field(
        description="Whether support or complaint handling is requested."
    )
    reasoning_summary: str


class AgentState(TypedDict):
    question: str
    requires_policy_agent: bool
    requires_support_agent: bool
    policy_result: str
    support_result: str
    final_answer: str


def create_llm_client():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    client = OpenAI(
        base_url=os.environ["VOICEFORGE_OPENAI_ENDPOINT"],
        api_key=token_provider,
    )

    return client


def build_graph(client, deployment):
    def supervisor_agent(state: AgentState) -> dict:
        print("AGENT: supervisor")

        response = client.responses.parse(
            model=deployment,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are an insurance support routing "
                        "supervisor. Identify whether the user "
                        "needs policy information, support, or "
                        "both. Do not perform business actions."
                    ),
                },
                {
                    "role": "user",
                    "content": state["question"],
                },
            ],
            text_format=ExecutionPlan,
        )

        plan = response.output_parsed

        if plan is None:
            raise RuntimeError("Supervisor plan missing")

        print("Policy required:", plan.requires_policy_agent)
        print("Support required:", plan.requires_support_agent)

        return {
            "requires_policy_agent": plan.requires_policy_agent,
            "requires_support_agent": plan.requires_support_agent,
        }

    def policy_agent(state: AgentState) -> dict:
        print("AGENT: policy")

        # Temporary response: real RAG integration comes next.
        return {
            "policy_result": (
                "Policy information retrieval requested."
            )
        }

    def support_agent(state: AgentState) -> dict:
        print("AGENT: support")

        # No ticket is created in this experiment.
        return {
            "support_result": (
                "Complaint handling requested. "
                "No support ticket created yet."
            )
        }

    def combine_results(state: AgentState) -> dict:
        print("NODE: combine_results")

        responses = [
            result
            for result in (
                state["policy_result"],
                state["support_result"],
            )
            if result
        ]

        if not responses:
            responses = [
                "I could not determine the required service."
            ]

        return {
            "final_answer": "\n".join(responses)
        }

    def route_policy(
        state: AgentState,
    ) -> Literal["policy", "skip"]:
        return (
            "policy"
            if state["requires_policy_agent"]
            else "skip"
        )

    def route_support(
        state: AgentState,
    ) -> Literal["support", "skip"]:
        return (
            "support"
            if state["requires_support_agent"]
            else "skip"
        )

    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("policy", policy_agent)
    builder.add_node("support", support_agent)
    builder.add_node("combine", combine_results)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_policy,
        {
            "policy": "policy",
            "skip": "support_router",
        },
    )

    # A lightweight routing node for the second decision.
    builder.add_node("support_router", lambda state: {})

    builder.add_edge("policy", "support_router")

    builder.add_conditional_edges(
        "support_router",
        route_support,
        {
            "support": "support",
            "skip": "combine",
        },
    )

    builder.add_edge("support", "combine")
    builder.add_edge("combine", END)

    return builder.compile()


def main():
    client = create_llm_client()

    deployment = os.environ[
        "VOICEFORGE_CHAT_DEPLOYMENT"
    ]

    graph = build_graph(client, deployment)

    question = (
        "What are my hospitalization benefits? "
        "Also, I want to raise a complaint "
        "about my delayed claim."
    )

    print("\n--- CUSTOMER REQUEST ---")
    print(question)

    result = graph.invoke({
        "question": question,
        "requires_policy_agent": False,
        "requires_support_agent": False,
        "policy_result": "",
        "support_result": "",
        "final_answer": "",
    })

    print("\n--- FINAL RESULT ---")
    print(result["final_answer"])

    assert result["requires_policy_agent"]
    assert result["requires_support_agent"]
    assert result["policy_result"]
    assert result["support_result"]

    print("\nLLM MULTI-AGENT WORKFLOW: PASSED")


if __name__ == "__main__":
    main()
