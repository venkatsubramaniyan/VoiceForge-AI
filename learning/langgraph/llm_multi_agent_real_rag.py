
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from langgraph.graph import START, END, StateGraph

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator


load_dotenv()


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(f"Missing .env setting: {name}")

    return value


class ExecutionPlan(BaseModel):
    requires_policy_agent: bool
    requires_support_agent: bool

    policy_question: str = Field(
        description=(
            "Extract only the policy-related question. "
            "Use an empty string when no policy question exists."
        )
    )


class AgentState(TypedDict):
    question: str
    requires_policy_agent: bool
    requires_support_agent: bool
    policy_question: str
    policy_result: str
    support_result: str
    citations: list[dict]
    has_sufficient_evidence: bool
    final_answer: str


def create_services():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    openai_client = OpenAI(
        base_url=required_setting(
            "VOICEFORGE_OPENAI_ENDPOINT"
        ),
        api_key=token_provider,
    )

    search_client = SearchClient(
        endpoint=required_setting(
            "VOICEFORGE_SEARCH_ENDPOINT"
        ),
        index_name=required_setting(
            "VOICEFORGE_SEARCH_INDEX"
        ),
        credential=credential,
    )

    retrieval_service = AzureSearchRetrievalService(
        search_client=search_client,
        embedding_client=openai_client,
        embedding_deployment=required_setting(
            "VOICEFORGE_EMBEDDING_DEPLOYMENT"
        ),
    )

    generator = GroundedAnswerGenerator(
        client=openai_client,
        deployment=required_setting(
            "VOICEFORGE_CHAT_DEPLOYMENT"
        ),
    )

    return openai_client, retrieval_service, generator


def build_graph(
    openai_client,
    retrieval_service,
    generator,
    deployment,
    authorized_principals,
):
    def supervisor(state: AgentState) -> dict:
        print("AGENT: supervisor")

        response = openai_client.responses.parse(
            model=deployment,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are an insurance routing supervisor. "
                        "Determine whether the customer needs "
                        "policy information, complaint support, "
                        "or both. Extract the policy question "
                        "without changing its meaning. "
                        "Do not answer questions or execute "
                        "business operations."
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
            raise RuntimeError("Missing supervisor plan")

        if (
            plan.requires_policy_agent
            and not plan.policy_question.strip()
        ):
            raise ValueError(
                "Supervisor selected Policy Agent "
                "without a policy question"
            )

        print(
            "Policy required:",
            plan.requires_policy_agent,
        )
        print(
            "Support required:",
            plan.requires_support_agent,
        )

        return {
            "requires_policy_agent":
                plan.requires_policy_agent,
            "requires_support_agent":
                plan.requires_support_agent,
            "policy_question": plan.policy_question,
        }

    def policy_agent(state: AgentState) -> dict:
        print("AGENT: policy")
        print("Using real Azure AI Search...")

        evidence = retrieval_service.retrieve(
            question=state["policy_question"],
            authorized_principals=authorized_principals,
            top_k=5,
        )

        print("Evidence chunks:", len(evidence))

        answer = generator.generate(
            question=state["policy_question"],
            evidence=evidence,
        )

        return {
            "policy_result": answer.answer,
            "citations": [
                citation.model_dump()
                for citation in answer.citations
            ],
            "has_sufficient_evidence":
                answer.has_sufficient_evidence,
        }

    def support_agent(state: AgentState) -> dict:
        print("AGENT: support")

        return {
            "support_result": (
                "Your complaint request has been identified. "
                "A support ticket has not been created yet."
            )
        }

    def support_router(state: AgentState) -> dict:
        return {}

    def combine(state: AgentState) -> dict:
        print("NODE: combine")

        parts = [
            part
            for part in (
                state["policy_result"],
                state["support_result"],
            )
            if part
        ]

        if not parts:
            parts = ["Unable to determine the request."]

        return {"final_answer": "\n\n".join(parts)}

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

    builder.add_node("supervisor", supervisor)
    builder.add_node("policy", policy_agent)
    builder.add_node("support_router", support_router)
    builder.add_node("support", support_agent)
    builder.add_node("combine", combine)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_policy,
        {
            "policy": "policy",
            "skip": "support_router",
        },
    )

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
    principals = [
        value.strip()
        for value in required_setting(
            "VOICEFORGE_EVAL_PRINCIPALS"
        ).split(",")
        if value.strip()
    ]

    if not principals:
        raise RuntimeError(
            "No evaluation principals configured"
        )

    client, retrieval, generator = create_services()

    graph = build_graph(
        openai_client=client,
        retrieval_service=retrieval,
        generator=generator,
        deployment=required_setting(
            "VOICEFORGE_CHAT_DEPLOYMENT"
        ),
        authorized_principals=principals,
    )

    question = (
        "What are the delivery benefits? "
        "Also, I want to raise a complaint "
        "about my delayed claim."
    )

    print("\n--- CUSTOMER REQUEST ---")
    print(question)

    result = graph.invoke({
        "question": question,
        "requires_policy_agent": False,
        "requires_support_agent": False,
        "policy_question": "",
        "policy_result": "",
        "support_result": "",
        "citations": [],
        "has_sufficient_evidence": False,
        "final_answer": "",
    })

    print("\n--- FINAL ANSWER ---")
    print(result["final_answer"])

    print("\n--- CITATIONS ---")

    for citation in result["citations"]:
        print("Document:", citation["document_name"])
        print("Pages:", citation["page_numbers"])
        print("Chunk:", citation["chunk_id"])
        print()

    print(
        "Sufficient evidence:",
        result["has_sufficient_evidence"],
    )

    assert result["requires_policy_agent"]
    assert result["requires_support_agent"]
    assert result["policy_result"]
    assert result["support_result"]

    if result["has_sufficient_evidence"]:
        assert result["citations"]
    else:
        assert not result["citations"]

    assert "not been created" in result["support_result"]

    print("\nMULTI-AGENT REAL RAG TEST: PASSED")


if __name__ == "__main__":
    main()
