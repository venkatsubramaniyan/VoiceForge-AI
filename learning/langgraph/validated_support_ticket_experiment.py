
from pathlib import Path
from uuid import uuid4

from complaint_extraction_experiment import (
    create_client,
    extract_complaint,
    validate_complaint,
)
from voiceforge.support.tickets import SupportTicketService


DATABASE = Path(
    "learning/langgraph/validated_support_tickets.db"
)

# Trusted test identity, not LLM-generated.
CUSTOMER_ID = "customer_101"

# Learning-only claim ownership fixture.
# Production ownership will be checked against
# an authenticated insurance claims backend.
TEST_CLAIM_OWNERS = {
    "CLM-2026-1045": "customer_101",
}


def process_complaint(
    client,
    service,
    customer_id: str,
    question: str,
    request_id: str,
):
    print("\nCustomer:", question)

    details = extract_complaint(client, question)

    print("Extracted claim ID:", details.claim_id)
    print("Description:", details.description)

    missing = validate_complaint(details)

    if missing:
        print("STATUS: MORE_INFORMATION_REQUIRED")
        print("Missing fields:", missing)

        return {
            "status": "more_information_required",
            "ticket": None,
        }

    # Verify ownership through trusted test data.
    if TEST_CLAIM_OWNERS.get(details.claim_id) != customer_id:
        print("STATUS: ACCESS_DENIED")

        return {
            "status": "access_denied",
            "ticket": None,
        }

    # Use original customer text for a stable
    # description across repeated requests.
    description = (
        f"Claim {details.claim_id}: {question.strip()}"
    )

    ticket = service.create_ticket(
        customer_id=customer_id,
        description=description,
        idempotency_key=request_id,
    )

    print("STATUS: TICKET_CREATED_OR_RETRIEVED")
    print("Ticket ID:", ticket["ticket_id"])

    return {
        "status": "ticket_created",
        "ticket": ticket,
    }


def main():
    client = create_client()
    service = SupportTicketService(DATABASE)

    print("\n--- TEST 1: COMPLETE COMPLAINT ---")

    question = (
        "My claim CLM-2026-1045 has been delayed "
        "for 20 days. I want to raise a complaint."
    )

    request_id = f"complaint-{uuid4().hex}"

    result = process_complaint(
        client,
        service,
        CUSTOMER_ID,
        question,
        request_id,
    )

    assert result["status"] == "ticket_created"

    ticket_id = result["ticket"]["ticket_id"]

    persisted = service.get_ticket(
        ticket_id,
        CUSTOMER_ID,
    )

    assert persisted["ticket_id"] == ticket_id

    print("\n--- TEST 2: REPEAT SAME REQUEST ---")

    retry = process_complaint(
        client,
        service,
        CUSTOMER_ID,
        question,
        request_id,
    )

    assert retry["ticket"]["ticket_id"] == ticket_id

    print("Same ticket returned: True")

    print("\n--- TEST 3: MISSING CLAIM ID ---")

    incomplete = process_complaint(
        client,
        service,
        CUSTOMER_ID,
        "My claim is delayed. I want to complain.",
        f"complaint-{uuid4().hex}",
    )

    assert (
        incomplete["status"]
        == "more_information_required"
    )
    assert incomplete["ticket"] is None

    print("\n--- TEST 4: CLAIM OWNERSHIP DENIED ---")

    denied = process_complaint(
        client,
        service,
        "different_customer",
        question,
        f"complaint-{uuid4().hex}",
    )

    assert denied["status"] == "access_denied"
    assert denied["ticket"] is None

    print("\nVALIDATED SUPPORT TICKET: PASSED")


if __name__ == "__main__":
    main()
