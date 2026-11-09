
from collections.abc import Callable

from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
)
from voiceforge.guardrails.tool_guardrail import (
    TicketCreator,
    TrustedTicketContext,
    create_authorized_ticket,
)


def create_confirmed_support_ticket(
    *,
    context: TrustedTicketContext,
    description: str,
    request_id: str,
    ticket_service: TicketCreator,
    confirmation_store: ConfirmationStore,
    owns_claim: Callable[[str, str], bool],
) -> dict:
    """
    Connect trusted claim ownership, SQLite confirmation
    and existing support ticket creation.

    The caller must construct context from trusted
    authenticated application state.
    """

    if not request_id.strip():
        raise ValueError("Request ID is required.")

    if context.confirmation_id != request_id:
        raise PermissionError(
            "Confirmation does not match this request."
        )

    def verify_and_consume_confirmation(
        customer_id: str,
        claim_id: str,
        confirmation_id: str,
    ) -> bool:
        return confirmation_store.consume_confirmation(
            request_id=confirmation_id,
            customer_id=customer_id,
            claim_id=claim_id,
            description=description,
        )

    return create_authorized_ticket(
        context=context,
        description=description,
        idempotency_key=request_id,
        ticket_service=ticket_service,
        owns_claim=owns_claim,
        confirmation_verified=verify_and_consume_confirmation,
    )
