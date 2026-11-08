
from pathlib import Path
from uuid import uuid4

from voiceforge.support.tickets import SupportTicketService


DATABASE = Path("learning/langgraph/support_tickets.db")


def main():
    service = SupportTicketService(DATABASE)

    request_id = f"complaint-{uuid4().hex}"

    print("\n--- CREATE SUPPORT TICKET ---")

    ticket = service.create_ticket(
        customer_id="customer_101",
        description="My insurance claim is delayed.",
        idempotency_key=request_id,
    )

    print("Ticket ID:", ticket["ticket_id"])
    print("Status:", ticket["status"])

    assert ticket["status"] == "open"

    print("\n--- REPEAT SAME REQUEST ---")

    repeated_ticket = service.create_ticket(
        customer_id="customer_101",
        description="My insurance claim is delayed.",
        idempotency_key=request_id,
    )

    assert (
        repeated_ticket["ticket_id"]
        == ticket["ticket_id"]
    )

    print(
        "Same ticket returned:",
        repeated_ticket["ticket_id"]
        == ticket["ticket_id"],
    )

    print("\n--- READ PERSISTED TICKET ---")

    restored_service = SupportTicketService(DATABASE)

    restored_ticket = restored_service.get_ticket(
        ticket["ticket_id"],
        "customer_101",
    )

    assert restored_ticket == ticket

    print("Retrieved ticket:", restored_ticket["ticket_id"])

    print("\nSUPPORT TICKET SERVICE: PASSED")


if __name__ == "__main__":
    main()
