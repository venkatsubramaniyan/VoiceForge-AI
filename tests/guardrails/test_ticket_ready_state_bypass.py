
from unittest.mock import Mock

import sqlite3

import pytest

from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
)
from voiceforge.guardrails.recoverable_ticket_adapter import (
    create_recoverable_ticket,
)
from voiceforge.guardrails.ticket_execution_ledger import (
    TicketExecutionLedger,
)
from voiceforge.guardrails.tool_guardrail import (
    TrustedTicketContext,
)


@pytest.mark.parametrize(
    "status",
    ["ready", "recovery_required"],
)
def test_unconfirmed_ledger_record_cannot_authorize_ticket(
    tmp_path,
    status,
):
    database_path = tmp_path / "executions.db"
    confirmation_store = ConfirmationStore(
        tmp_path / "confirmations.db"
    )

    ledger = TicketExecutionLedger(database_path)

    # A ready record exists, but no customer
    # confirmation has been created or approved.
    ledger.register(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="claim-001",
        description="Claim settlement complaint",
    )
    if status == "recovery_required":
        with sqlite3.connect(database_path) as connection:
            connection.execute(
                """
                UPDATE ticket_execution_ledger
                SET status = 'recovery_required'
                WHERE request_id = 'request-001'
                """
            )

    service = Mock()

    context = TrustedTicketContext(
        customer_id="customer-101",
        claim_id="claim-001",
        confirmation_id="request-001",
    )

    with pytest.raises(PermissionError):
        create_recoverable_ticket(
            context=context,
            description="Claim settlement complaint",
            request_id="request-001",
            ticket_service=service,
            confirmation_store=confirmation_store,
            execution_ledger=ledger,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()

    # Neither a ready nor recovery record is an authorization source.
    assert ledger.begin_recovery_attempt(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="claim-001",
        description="Claim settlement complaint",
    ) is False
