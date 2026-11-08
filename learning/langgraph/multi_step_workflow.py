
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class TicketState(TypedDict):
    question: str
    issue_category: str
    description: str
    is_valid: bool
    ticket_reference: str


def collect_ticket_details(state: TicketState) -> dict:
    print("NODE: collect_ticket_details")

    return {
        "issue_category": "claim_delay",
        "description": state["question"],
    }


def validate_ticket_details(state: TicketState) -> dict:
    print("NODE: validate_ticket_details")

    valid = bool(
        state["issue_category"].strip()
        and state["description"].strip()
    )

    return {"is_valid": valid}


def prepare_ticket(state: TicketState) -> dict:
    print("NODE: prepare_ticket")

    if not state["is_valid"]:
        return {"ticket_reference": "INVALID"}

    return {"ticket_reference": "DRAFT-TICKET-001"}


builder = StateGraph(TicketState)

builder.add_node("collect_ticket_details", collect_ticket_details)
builder.add_node("validate_ticket_details", validate_ticket_details)
builder.add_node("prepare_ticket", prepare_ticket)

builder.add_edge(START, "collect_ticket_details")
builder.add_edge("collect_ticket_details", "validate_ticket_details")
builder.add_edge("validate_ticket_details", "prepare_ticket")
builder.add_edge("prepare_ticket", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "question": "My claim has been pending for 20 days.",
            "issue_category": "",
            "description": "",
            "is_valid": False,
            "ticket_reference": "",
        }
    )

    print("\n--- FINAL WORKFLOW STATE ---")

    for key, value in result.items():
        print(f"{key}: {value}")
