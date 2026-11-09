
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


CUSTOMER_ID = "customer-101"
CLAIM_ID = "CLM-2026-1045"
REQUEST_ID = "request-001"


@pytest.fixture
def setup_services(tmp_path):
    store = ConfirmationStore(
        tmp_path / "confirmations.db"
    )

    ticket_service = Mock()
    ticket_service.create_ticket.return_value = {
        "ticket_id": "TKT-001",
    }

    store.create_pending(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
    )

    context = TrustedTicketContext(
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        confirmation_id=REQUEST_ID,
    )

    return store, ticket_service, context


def approve(store):
    assert store.record_decision(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        confirmed=True,
        description="Claim settlement complaint",
    )


def execute(
    store,
    ticket_service,
    context,
    owns_claim,
):
    return create_confirmed_support_ticket(
        context=context,
        description="Claim settlement complaint",
        request_id=REQUEST_ID,
        ticket_service=ticket_service,
        confirmation_store=store,
        owns_claim=owns_claim,
    )


def test_authorized_ticket_creation(setup_services):
    store, service, context = setup_services
    approve(store)

    result = execute(
        store,
        service,
        context,
        owns_claim=lambda customer, claim: True,
    )

    assert result["ticket_id"] == "TKT-001"

    service.create_ticket.assert_called_once_with(
        customer_id=CUSTOMER_ID,
        description="Claim settlement complaint",
        idempotency_key=REQUEST_ID,
    )


def test_wrong_claim_ownership(setup_services):
    store, service, context = setup_services
    approve(store)

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            context,
            owns_claim=lambda customer, claim: False,
        )

    service.create_ticket.assert_not_called()

    # Ownership rejection must not consume confirmation.
    assert store.consume_confirmation(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
    )


def test_mismatched_confirmation_id(setup_services):
    store, service, context = setup_services
    approve(store)

    invalid_context = TrustedTicketContext(
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        confirmation_id="different-request",
    )

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            invalid_context,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()

    # Mismatch must not consume the valid confirmation.
    assert store.consume_confirmation(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
    )


def test_pending_confirmation_rejected(setup_services):
    store, service, context = setup_services

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            context,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()


def test_approved_description_cannot_authorize_changed_description(
    setup_services,
):
    store, service, context = setup_services
    approve(store)

    with pytest.raises(PermissionError):
        create_confirmed_support_ticket(
            context=context,
            description="Approve a different payment",
            request_id=REQUEST_ID,
            ticket_service=service,
            confirmation_store=store,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()


@pytest.mark.parametrize(
    "customer_id,claim_id",
    [
        ("customer-999", CLAIM_ID),
        (CUSTOMER_ID, "CLM-WRONG"),
    ],
)
def test_wrong_customer_or_claim_cannot_use_confirmation(
    setup_services,
    customer_id,
    claim_id,
):
    store, service, _ = setup_services
    approve(store)
    context = TrustedTicketContext(
        customer_id=customer_id,
        claim_id=claim_id,
        confirmation_id=REQUEST_ID,
    )

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            context,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()


def test_confirmation_for_wrong_action_is_rejected(
    tmp_path,
):
    store = ConfirmationStore(tmp_path / "confirmations.db")
    store.create_pending(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        action="support_ticket.delete",
    )
    assert store.record_decision(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        confirmed=True,
        description="Claim settlement complaint",
    )
    service = Mock()
    context = TrustedTicketContext(
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        confirmation_id=REQUEST_ID,
    )

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            context,
            owns_claim=lambda customer, claim: True,
        )

    service.create_ticket.assert_not_called()


def test_consumed_confirmation_cannot_replay(setup_services):
    store, service, context = setup_services
    approve(store)

    first = execute(
        store,
        service,
        context,
        owns_claim=lambda customer, claim: True,
    )

    assert first["ticket_id"] == "TKT-001"

    with pytest.raises(PermissionError):
        execute(
            store,
            service,
            context,
            owns_claim=lambda customer, claim: True,
        )

    # Exactly one ticket-service invocation.
    service.create_ticket.assert_called_once()
