
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class TicketState(TypedDict):
    question: str
    issue_category: str
    description: str
    is_valid: bool
    ticket_reference: str
    status: str


def collect_ticket_details(state: TicketState) -> dict:
    print("NODE: collect_ticket_details")

    question = state["question"].strip()

    return {
        "issue_category": "claim_delay" if question else "",
        "description": question,
    }


def validate_ticket_details(state: TicketState) -> dict:
    print("NODE: validate_ticket_details")

    valid = bool(
        state["issue_category"].strip()
        and state["description"].strip()
    )

    return {"is_valid": valid}


def route_after_validation(
    state: TicketState,
) -> Literal["valid", "invalid"]:
    return "valid" if state["is_valid"] else "invalid"


def prepare_ticket(state: TicketState) -> dict:
    print("NODE: prepare_ticket")

    return {
        "ticket_reference": "DRAFT-TICKET-001",
        "status": "draft_prepared",
    }


def reject_ticket(state: TicketState) -> dict:
    print("NODE: reject_ticket")

    return {
        "ticket_reference": "",
        "status": "rejected_missing_details",
    }


builder = StateGraph(TicketState)

builder.add_node("collect_ticket_details", collect_ticket_details)
builder.add_node("validate_ticket_details", validate_ticket_details)
builder.add_node("prepare_ticket", prepare_ticket)
builder.add_node("reject_ticket", reject_ticket)

builder.add_edge(START, "collect_ticket_details")
builder.add_edge("collect_ticket_details", "validate_ticket_details")

builder.add_conditional_edges(
    "validate_ticket_details",
    route_after_validation,
    {
        "valid": "prepare_ticket",
        "invalid": "reject_ticket",
    },
)

builder.add_edge("prepare_ticket", END)
builder.add_edge("reject_ticket", END)

graph = builder.compile()


def run_workflow(question: str) -> dict:
    initial_state: TicketState = {
        "question": question,
        "issue_category": "",
        "description": "",
        "is_valid": False,
        "ticket_reference": "",
        "status": "new",
    }

    return graph.invoke(initial_state)


if __name__ == "__main__":
    print("\n--- TEST 1: VALID REQUEST ---")

    valid_result = run_workflow(
        "My insurance claim has been pending for 20 days."
    )

    print("Final status:", valid_result["status"])
    print("Ticket:", valid_result["ticket_reference"])

    assert valid_result["status"] == "draft_prepared"

    print("\n--- TEST 2: INVALID REQUEST ---")

    invalid_result = run_workflow("   ")

    print("Final status:", invalid_result["status"])
    print("Ticket:", invalid_result["ticket_reference"])

    assert invalid_result["status"] == "rejected_missing_details"
    assert invalid_result["ticket_reference"] == ""

    print("\nBOTH WORKFLOWS PASSED")
