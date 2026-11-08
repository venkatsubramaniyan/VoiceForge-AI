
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
from voiceforge.support.tickets import SupportTicketService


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
            "The specific policy question to retrieve evidence for. "
            "Empty when policy information is not requested."
        )
    )


class AgentState(TypedDict):
    question: str
    requires_policy_agent: bool
    requires_support_agent: bool
    policy_question: str
    policy_result: str
    support_result: str
    ticket_id: str
    citations: list[dict]
    final_answer: str


def create_services():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    client = OpenAI(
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

    retrieval = AzureSearchRetrievalService(
        search_client=search_client,
        embedding_client=client,
        embedding_deployment=required_setting(
            "VOICEFORGE_EMBEDDING_DEPLOYMENT"
        ),
    )

    generator = GroundedAnswerGenerator(
        client=client,
        deployment=required_setting(
            "VOICEFORGE_CHAT_DEPLOYMENT"
        ),
    )

    tickets = SupportTicketService(
        required_setting("VOICEFORGE_SUPPORT_DB_PATH")
    )

    return client, retrieval, generator, tickets


def build_graph(client, retrieval, generator, tickets):
    deployment = required_setting(
        "VOICEFORGE_CHAT_DEPLOYMENT"
    )

    principals = [
        value.strip()
        for value in required_setting(
            "VOICEFORGE_EVAL_PRINCIPALS"
        ).split(",")
        if value.strip()
    ]

    # Trusted local test fixture, NOT an authenticated identity.
    test_customer_id = "customer_101"
    test_request_id = "module9-combined-complaint-001"
    complaint_description = "My insurance claim is delayed."

    def supervisor(state: AgentState) -> dict:
        print("AGENT: supervisor")

        response = client.responses.parse(
            model=deployment,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Classify an insurance customer's request. "
                        "Select policy information, support handling, "
                        "or both. Extract the policy question. "
                        "Do not perform business operations."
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

        if (
            plan.requires_policy_agent
            and not plan.policy_question.strip()
        ):
            raise ValueError("Policy question missing")

        print("Policy required:", plan.requires_policy_agent)
        print("Support required:", plan.requires_support_agent)

        return {
            "requires_policy_agent": plan.requires_policy_agent,
            "requires_support_agent": plan.requires_support_agent,
            "policy_question": plan.policy_question,
        }

    def policy_agent(state: AgentState) -> dict:
        print("AGENT: policy")

        evidence = retrieval.retrieve(
            question=state["policy_question"],
            authorized_principals=principals,
            top_k=5,
        )

        print("Retrieved chunks:", len(evidence))

        answer = generator.generate(
            question=state["policy_question"],
            evidence=evidence,
        )

        return {
            "policy_result": answer.answer,
            "citations": [
                item.model_dump()
                for item in answer.citations
            ],
        }

    def support_agent(state: AgentState) -> dict:
        print("AGENT: support")

        # This is a controlled local test operation.
        # Customer identity and request ID are trusted
        # test fixtures, not extracted from LLM output.
        ticket = tickets.create_ticket(
            customer_id=test_customer_id,
            description=complaint_description,
            idempotency_key=test_request_id,
        )

        print("Ticket created/retrieved:", ticket["ticket_id"])

        return {
            "ticket_id": ticket["ticket_id"],
            "support_result": (
                f"Support ticket {ticket['ticket_id']} "
                f"is currently {ticket['status']}."
            ),
        }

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

        return {
            "final_answer": "\n\n".join(parts)
            if parts
            else "Unable to determine the requested service."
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

    builder.add_node("supervisor", supervisor)
    builder.add_node("policy", policy_agent)
    builder.add_node("support_router", lambda state: {})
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
    client, retrieval, generator, tickets = (
        create_services()
    )

    graph = build_graph(
        client, retrieval, generator, tickets
    )

    question = (
        "What are the delivery benefits? "
        "Also, I want to raise a complaint "
        "about my delayed claim."
    )

    print("\n--- MULTI-AGENT INTEGRATION TEST ---")
    print("Question:", question)

    result = graph.invoke({
        "question": question,
        "requires_policy_agent": False,
        "requires_support_agent": False,
        "policy_question": "",
        "policy_result": "",
        "support_result": "",
        "ticket_id": "",
        "citations": [],
        "final_answer": "",
    })

    print("\n--- FINAL ANSWER ---")
    print(result["final_answer"])

    print("\n--- CITATIONS ---")

    for citation in result["citations"]:
        print("Document:", citation["document_name"])
        print("Pages:", citation["page_numbers"])

    print("\nTicket ID:", result["ticket_id"])

    assert result["requires_policy_agent"]
    assert result["requires_support_agent"]
    assert result["policy_result"]
    assert result["citations"]
    assert result["ticket_id"].startswith("TKT-")

    persisted = tickets.get_ticket(
        result["ticket_id"],
        "customer_101",
    )

    assert persisted["status"] == "open"

    print("Persisted ticket verified:", persisted["ticket_id"])
    print("\nMULTI-AGENT TICKET INTEGRATION: PASSED")


if __name__ == "__main__":
    main()
