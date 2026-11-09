
from unittest.mock import Mock

import pytest

from voiceforge.guardrails.authorized_ticket_adapter import (
    create_confirmed_support_ticket,
)
from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
)
from voiceforge.guardrails.tool_guardrail import (
    TrustedTicketContext,
)


def test_ticket_failure_consumes_confirmation(tmp_path):
    store = ConfirmationStore(
        tmp_path / "confirmations.db"
    )

    store.create_pending(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="claim-001",
    )

    assert store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
        description="Claim settlement complaint",
    )

    service = Mock()

    # Simulate a database failure during ticket creation.
    service.create_ticket.side_effect = RuntimeError(
        "Simulated ticket database failure"
    )

    context = TrustedTicketContext(
        customer_id="customer-101",
        claim_id="claim-001",
        confirmation_id="request-001",
    )

    def execute():
        return create_confirmed_support_ticket(
            context=context,
            description="Claim settlement complaint",
            request_id="request-001",
            ticket_service=service,
            confirmation_store=store,
            owns_claim=lambda customer, claim: True,
        )

    # First attempt: ticket creation fails.
    with pytest.raises(
        RuntimeError,
        match="Simulated ticket database failure",
    ):
        execute()

    service.create_ticket.assert_called_once()

    # Retry: current implementation rejects the request
    # because the confirmation was already consumed.
    with pytest.raises(
        PermissionError,
        match="Customer confirmation not verified",
    ):
        execute()

    # No second ticket creation attempt occurred.
    service.create_ticket.assert_called_once()

    print(
        "CONFIRMED: Current adapter cannot retry "
        "after ticket creation failure."
    )
