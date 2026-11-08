
import os
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph

from llm_multi_agent_real_rag import (
    ExecutionPlan,
    create_services,
)
from complaint_extraction_experiment import (
    extract_complaint,
    validate_complaint,
)
from voiceforge.support.tickets import SupportTicketService


load_dotenv()


DATABASE = Path(
    "learning/langgraph/integrated_support_tickets.db"
)

# Trusted test fixture only.
# Real production ownership must be verified
# using an authenticated claims backend.
TEST_CLAIM_OWNERS = {
    "CLM-2026-1045": "customer_101",
}


class AgentState(TypedDict):
    question: str
    customer_id: str
    request_id: str

    requires_policy_agent: bool
    requires_support_agent: bool

    policy_question: str
    policy_result: str
    citations: list[dict]

    support_result: str
    support_status: str
    ticket_id: str

    final_answer: str


def build_graph(
    client,
    retrieval,
    generator,
    tickets,
    principals,
):
    deployment = os.environ[
        "VOICEFORGE_CHAT_DEPLOYMENT"
    ]

    def supervisor(state: AgentState) -> dict:
        print("AGENT: supervisor")

        response = client.responses.parse(
            model=deployment,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are an insurance routing supervisor. "
                        "Identify whether the customer requests "
                        "policy information, support handling, "
                        "or both. Extract the policy question. "
                        "Do not invent customer information. "
                        "Do not execute business operations."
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
            raise RuntimeError(
                "Supervisor did not return a plan"
            )

        if (
            plan.requires_policy_agent
            and not plan.policy_question.strip()
        ):
            raise ValueError(
                "Policy question missing from plan"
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

        evidence = retrieval.retrieve(
            question=state["policy_question"],
            authorized_principals=principals,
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
        }

    def support_agent(state: AgentState) -> dict:
        print("AGENT: support")

        details = extract_complaint(
            client,
            state["question"],
        )

        print("Extracted claim ID:", details.claim_id)

        missing = validate_complaint(details)

        if missing:
            print("SUPPORT: MORE_INFORMATION_REQUIRED")

            return {
                "support_status":
                    "more_information_required",
                "support_result": (
                    "Please provide your claim ID "
                    "so I can proceed with your complaint."
                ),
                "ticket_id": "",
            }

        # Controlled learning-only ownership check.
        owner = TEST_CLAIM_OWNERS.get(
            details.claim_id
        )

        if owner != state["customer_id"]:
            print("SUPPORT: ACCESS_DENIED")

            return {
                "support_status": "access_denied",
                "support_result": (
                    "I cannot process this complaint "
                    "without verifying your authorization "
                    "for the claim."
                ),
                "ticket_id": "",
            }

        # Original request text provides a stable
        # description across LLM retries.
        description = (
            f"Claim {details.claim_id}: "
            f"{state['question'].strip()}"
        )

        ticket = tickets.create_ticket(
            customer_id=state["customer_id"],
            description=description,
            idempotency_key=state["request_id"],
        )

        print(
            "SUPPORT: TICKET_CREATED_OR_RETRIEVED"
        )
        print("Ticket ID:", ticket["ticket_id"])

        return {
            "support_status": "ticket_created",
            "ticket_id": ticket["ticket_id"],
            "support_result": (
                f"Support ticket {ticket['ticket_id']} "
                f"is currently {ticket['status']}."
            ),
        }

    def combine(state: AgentState) -> dict:
        print("NODE: combine")

        parts = [
            value
            for value in (
                state["policy_result"],
                state["support_result"],
            )
            if value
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
    builder.add_node(
        "support_router",
        lambda state: {},
    )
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


def execute_workflow(
    graph,
    customer_id: str,
    question: str,
) -> dict:
    print("\nCustomer ID:", customer_id)
    print("Question:", question)

    result = graph.invoke({
        "question": question,
        "customer_id": customer_id,
        "request_id": f"complaint-{uuid4().hex}",
        "requires_policy_agent": False,
        "requires_support_agent": False,
        "policy_question": "",
        "policy_result": "",
        "citations": [],
        "support_result": "",
        "support_status": "",
        "ticket_id": "",
        "final_answer": "",
    })

    print("\n--- WORKFLOW RESULT ---")
    print("Support status:", result["support_status"])
    print("Ticket ID:", result["ticket_id"])
    print("Citation count:", len(result["citations"]))
    print("Support response:", result["support_result"])

    return result


def main():
    client, retrieval, generator = create_services()

    principals = [
        value.strip()
        for value in os.environ[
            "VOICEFORGE_EVAL_PRINCIPALS"
        ].split(",")
        if value.strip()
    ]

    if not principals:
        raise RuntimeError(
            "No evaluation principals configured"
        )

    tickets = SupportTicketService(DATABASE)

    graph = build_graph(
        client,
        retrieval,
        generator,
        tickets,
        principals,
    )

    complete_question = (
        "What are the delivery benefits? "
        "Also, my claim CLM-2026-1045 has been "
        "delayed for 20 days and I want to "
        "raise a complaint."
    )

    print("\n=== TEST 1: VALID COMPLAINT ===")

    valid = execute_workflow(
        graph,
        customer_id="customer_101",
        question=complete_question,
    )

    assert valid["requires_policy_agent"]
    assert valid["requires_support_agent"]
    assert valid["policy_result"]
    assert valid["citations"]
    assert valid["support_status"] == "ticket_created"
    assert valid["ticket_id"].startswith("TKT-")

    persisted = tickets.get_ticket(
        valid["ticket_id"],
        "customer_101",
    )

    assert persisted["status"] == "open"

    print("Persisted ticket verified")

    print("\n=== TEST 2: MISSING CLAIM ID ===")

    incomplete = execute_workflow(
        graph,
        customer_id="customer_101",
        question=(
            "What are the delivery benefits? "
            "Also, my claim is delayed and "
            "I want to raise a complaint."
        ),
    )

    assert incomplete["requires_support_agent"]
    assert (
        incomplete["support_status"]
        == "more_information_required"
    )
    assert incomplete["ticket_id"] == ""

    print("\n=== TEST 3: OWNERSHIP DENIED ===")

    denied = execute_workflow(
        graph,
        customer_id="different_customer",
        question=complete_question,
    )

    assert denied["requires_support_agent"]
    assert denied["support_status"] == "access_denied"
    assert denied["ticket_id"] == ""

    print(
        "\nVALIDATED MULTI-AGENT WORKFLOW: PASSED"
    )


if __name__ == "__main__":
    main()
