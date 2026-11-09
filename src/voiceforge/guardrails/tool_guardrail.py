
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


class TicketCreator(Protocol):
    def create_ticket(
        self,
        customer_id: str,
        description: str,
        idempotency_key: str,
    ) -> dict:
        ...


@dataclass(frozen=True)
class TrustedTicketContext:
    # Constructed by the trusted application layer,
    # never from LLM-generated arguments.
    customer_id: str
    claim_id: str
    confirmation_id: str


def create_authorized_ticket(
    *,
    context: TrustedTicketContext,
    description: str,
    idempotency_key: str,
    ticket_service: TicketCreator,
    owns_claim: Callable[[str, str], bool],
    confirmation_verified: Callable[[str, str, str], bool],
) -> dict:
    """
    Guard support-ticket creation with trusted checks.

    Both callbacks must query trusted backend state.
    The LLM must not control their results.
    """

    if not context.customer_id.strip():
        raise PermissionError("Authenticated customer is required.")

    if not context.claim_id.strip():
        raise ValueError("Claim ID is required.")

    if not description.strip():
        raise ValueError("Ticket description is required.")

    if not idempotency_key.strip():
        raise ValueError("Idempotency key is required.")

    if not owns_claim(context.customer_id, context.claim_id):
        raise PermissionError("Claim ownership verification failed.")

    if not context.confirmation_id.strip():
        raise PermissionError("Customer confirmation is required.")

    if not confirmation_verified(
        context.customer_id,
        context.claim_id,
        context.confirmation_id,
    ):
        raise PermissionError("Customer confirmation not verified.")

    return ticket_service.create_ticket(
        customer_id=context.customer_id,
        description=description,
        idempotency_key=idempotency_key,
    )
