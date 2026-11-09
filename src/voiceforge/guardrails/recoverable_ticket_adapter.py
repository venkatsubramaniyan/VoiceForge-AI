from collections.abc import Callable
from threading import Event, Thread
from uuid import uuid4

from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
    TICKET_CREATE_ACTION,
)
from voiceforge.guardrails.ticket_execution_ledger import (
    TicketExecutionLedger,
)
from voiceforge.guardrails.tool_guardrail import (
    TicketCreator,
    TrustedTicketContext,
)


def create_recoverable_ticket(
    *,
    context: TrustedTicketContext,
    description: str,
    request_id: str,
    ticket_service: TicketCreator,
    confirmation_store: ConfirmationStore,
    execution_ledger: TicketExecutionLedger,
    owns_claim: Callable[[str, str], bool],
) -> dict:
    """
    Create a confirmed ticket with durable crash reconciliation.

    The confirmation reservation is persisted before ledger registration.
    A retry can reconcile a reservation if a process stops between those
    separate SQLite operations. The trusted backend must construct context
    and perform the claim-ownership check.
    """

    if not context.customer_id.strip():
        raise PermissionError(
            "Authenticated customer required."
        )

    if not context.claim_id.strip():
        raise ValueError("Claim ID required.")

    if not request_id.strip() or not description.strip():
        raise ValueError(
            "Request ID and description are required."
        )

    if context.confirmation_id != request_id:
        raise PermissionError(
            "Confirmation ID does not match request ID."
        )

    if not owns_claim(
        context.customer_id,
        context.claim_id,
    ):
        raise PermissionError(
            "Claim ownership verification failed."
        )

    authorization_token = (
        confirmation_store.reserve_ticket_operation(
            request_id=request_id,
            customer_id=context.customer_id,
            claim_id=context.claim_id,
            action=TICKET_CREATE_ACTION,
            description=description,
        )
    )
    if authorization_token is None:
        raise PermissionError(
            "No matching approved confirmation or reservation."
        )

    attempt = {
        "request_id": request_id,
        "customer_id": context.customer_id,
        "claim_id": context.claim_id,
        "description": description,
        "authorization_token": authorization_token,
    }

    if not execution_ledger.register_authorized(**attempt):
        raise PermissionError(
            "Execution ledger does not match the authorized operation."
        )

    owner_token = uuid4().hex
    acquired = execution_ledger.acquire_authorized_attempt(
        **attempt,
        owner_token=owner_token,
    )
    if not acquired:
        raise PermissionError(
            "Ticket operation is already processing or completed."
        )

    stop_heartbeat = Event()
    heartbeat_interval = max(
        min(execution_ledger.lease_seconds / 3, 10.0),
        0.01,
    )

    def renew_lease() -> None:
        while not stop_heartbeat.wait(heartbeat_interval):
            if not execution_ledger.renew_lease(
                request_id=request_id,
                owner_token=owner_token,
            ):
                return

    heartbeat = Thread(
        target=renew_lease,
        name=f"ticket-lease-{request_id}",
        daemon=True,
    )
    heartbeat.start()

    try:
        ticket = ticket_service.create_ticket(
            customer_id=context.customer_id,
            description=description,
            idempotency_key=request_id,
        )

        completed = execution_ledger.mark_completed(
            request_id=request_id,
            ticket_id=ticket["ticket_id"],
            owner_token=owner_token,
        )

        if not completed:
            raise RuntimeError(
                "Ticket was created but execution ownership "
                "was lost before completion could be recorded."
            )

        return ticket

    except Exception as error:
        recovery_recorded = (
            execution_ledger.mark_recovery_required(
                request_id,
                owner_token,
            )
        )
        if not recovery_recorded:
            raise RuntimeError(
                "Ticket execution failed after ownership was lost; "
                "retry with the same request ID to reconcile."
            ) from error
        raise

    finally:
        stop_heartbeat.set()
        heartbeat.join()
