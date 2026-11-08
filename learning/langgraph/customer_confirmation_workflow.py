
import argparse
import os
import sqlite3
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from complaint_extraction_experiment import (
    create_client,
    extract_complaint,
    validate_complaint,
)
from voiceforge.support.tickets import SupportTicketService


load_dotenv()


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing .env setting: {name}")
    return value


CHECKPOINT_DB = Path(required_setting(
    "VOICEFORGE_CONFIRMATION_CHECKPOINT_DB"
))

TICKET_DB = Path(required_setting(
    "VOICEFORGE_CONFIRMATION_TICKET_DB"
))

CUSTOMER_ID = "customer_101"

TEST_CLAIM_OWNERS = {
    "CLM-2026-1045": "customer_101",
}

QUESTION = (
    "My claim CLM-2026-1045 has been delayed "
    "for 20 days. I want to raise a complaint."
)


class ConfirmationState(TypedDict):
    customer_id: str
    question: str
    request_id: str
    claim_id: str
    description: str
    confirmed: bool
    status: str
    ticket_id: str


# FIX: Accept the SQLite checkpointer.
def build_graph(client, tickets, checkpointer):

    def validate_request(state: ConfirmationState) -> dict:
        print("NODE: validate_request")

        details = extract_complaint(
            client,
            state["question"],
        )

        missing = validate_complaint(details)

        if missing:
            raise ValueError(
                f"Missing complaint details: {missing}"
            )

        owner = TEST_CLAIM_OWNERS.get(details.claim_id)

        if owner != state["customer_id"]:
            raise PermissionError(
                "Customer is not authorized for this claim"
            )

        print("Validated claim ID:", details.claim_id)

        return {
            "claim_id": details.claim_id,
            "description": (
                f"Claim {details.claim_id}: "
                f"{state['question'].strip()}"
            ),
            "status": "awaiting_confirmation",
        }

    def request_confirmation(
        state: ConfirmationState,
    ) -> dict:
        print("NODE: request_confirmation")

        decision = interrupt({
            "message": "Confirm support ticket creation",
            "claim_id": state["claim_id"],
            "description": state["description"],
        })

        if type(decision) is not bool:
            raise ValueError(
                "Confirmation must be true or false"
            )

        return {"confirmed": decision}

    def route_confirmation(state: ConfirmationState) -> str:
        return (
            "create_ticket"
            if state["confirmed"]
            else "declined"
        )

    def create_ticket(state: ConfirmationState) -> dict:
        print("NODE: create_ticket")

        if (
            TEST_CLAIM_OWNERS.get(state["claim_id"])
            != state["customer_id"]
        ):
            raise PermissionError(
                "Claim ownership validation failed"
            )

        ticket = tickets.create_ticket(
            customer_id=state["customer_id"],
            description=state["description"],
            idempotency_key=state["request_id"],
        )

        print("Ticket ID:", ticket["ticket_id"])

        return {
            "ticket_id": ticket["ticket_id"],
            "status": "ticket_created",
        }

    def declined(state: ConfirmationState) -> dict:
        print("NODE: declined")

        return {
            "status": "declined",
            "ticket_id": "",
        }

    builder = StateGraph(ConfirmationState)

    builder.add_node("validate_request", validate_request)
    builder.add_node("request_confirmation", request_confirmation)
    builder.add_node("create_ticket", create_ticket)
    builder.add_node("declined", declined)

    builder.add_edge(START, "validate_request")

    builder.add_edge(
        "validate_request",
        "request_confirmation",
    )

    builder.add_conditional_edges(
        "request_confirmation",
        route_confirmation,
        {
            "create_ticket": "create_ticket",
            "declined": "declined",
        },
    )

    builder.add_edge("create_ticket", END)
    builder.add_edge("declined", END)

    # FIX: Compile the graph with SQLite persistence.
    return builder.compile(checkpointer=checkpointer)


def ticket_count_for_request(request_id: str) -> int:
    with sqlite3.connect(TICKET_DB) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*)
            FROM support_tickets
            WHERE customer_id = ?
              AND idempotency_key = ?
            """,
            (CUSTOMER_ID, request_id),
        ).fetchone()

    return row[0]


def main(mode: str, workflow_id: str):
    CHECKPOINT_DB.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "configurable": {
            "thread_id": workflow_id,
        }
    }

    tickets = SupportTicketService(TICKET_DB)

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DB)
    ) as saver:

        client = (
            create_client()
            if mode == "start"
            else None
        )

        # FIX: Pass the live SQLite saver to build_graph.
        graph = build_graph(client, tickets, saver)

        if mode == "start":
            if graph.get_state(config).values:
                raise RuntimeError(
                    "Workflow ID already exists"
                )

            if ticket_count_for_request(workflow_id):
                raise RuntimeError(
                    "Request ID already has a ticket"
                )

            result = graph.invoke(
                {
                    "customer_id": CUSTOMER_ID,
                    "question": QUESTION,
                    "request_id": workflow_id,
                    "claim_id": "",
                    "description": "",
                    "confirmed": False,
                    "status": "new",
                    "ticket_id": "",
                },
                config=config,
            )

            assert "__interrupt__" in result

            snapshot = graph.get_state(config)

            assert snapshot.next == (
                "request_confirmation",
            )

            assert ticket_count_for_request(
                workflow_id
            ) == 0

            print("\nWorkflow ID:", workflow_id)
            print("Status:", snapshot.values["status"])
            print("Next nodes:", snapshot.next)
            print("Tickets created: 0")
            print("CONFIRMATION INTERRUPT: PASSED")
            return

        snapshot = graph.get_state(config)

        if not snapshot.values:
            raise RuntimeError("Workflow not found")

        if mode == "status":
            print("Workflow ID:", workflow_id)
            print("Status:", snapshot.values["status"])
            print("Next nodes:", snapshot.next)
            print(
                "Ticket ID:",
                snapshot.values["ticket_id"],
            )
            return

        caller_customer_id = CUSTOMER_ID

        if (
            caller_customer_id
            != snapshot.values["customer_id"]
        ):
            raise PermissionError(
                "Cannot confirm another customer's request"
            )

        if not any(
            task.interrupts
            for task in snapshot.tasks
        ):
            raise RuntimeError(
                "Workflow is not awaiting confirmation"
            )

        confirmed = mode == "confirm"

        result = graph.invoke(
            Command(resume=confirmed),
            config=config,
        )

        final_snapshot = graph.get_state(config)

        assert final_snapshot.next == ()

        if confirmed:
            assert result["status"] == "ticket_created"
            assert result["ticket_id"].startswith("TKT-")

            assert ticket_count_for_request(
                workflow_id
            ) == 1

            persisted = tickets.get_ticket(
                result["ticket_id"],
                CUSTOMER_ID,
            )

            assert persisted["status"] == "open"

            print("Persisted ticket verified")

        else:
            assert result["status"] == "declined"
            assert result["ticket_id"] == ""

            assert ticket_count_for_request(
                workflow_id
            ) == 0

            print("No ticket created")

        print("\nFinal status:", result["status"])
        print("Ticket ID:", result["ticket_id"])
        print("Next nodes:", final_snapshot.next)
        print("CUSTOMER CONFIRMATION: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "confirm", "decline", "status"],
    )

    parser.add_argument(
        "--workflow-id",
        required=True,
    )

    args = parser.parse_args()

    main(args.mode, args.workflow_id)
