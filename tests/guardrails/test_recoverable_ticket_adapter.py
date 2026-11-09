
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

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
from voiceforge.support.tickets import SupportTicketService


CUSTOMER_ID = "customer-101"
CLAIM_ID = "CLM-2026-1045"
REQUEST_ID = "request-001"
DESCRIPTION = "Complaint about claim settlement"


class FailBeforeSave:
    def __init__(self, real_service):
        self.real_service = real_service
        self.calls = 0

    def create_ticket(
        self,
        customer_id,
        description,
        idempotency_key,
    ):
        self.calls += 1

        if self.calls == 1:
            raise RuntimeError("Failure before database save")

        return self.real_service.create_ticket(
            customer_id=customer_id,
            description=description,
            idempotency_key=idempotency_key,
        )


class FailAfterSave:
    def __init__(self, real_service):
        self.real_service = real_service
        self.calls = 0
        self.original_ticket_id = None

    def create_ticket(
        self,
        customer_id,
        description,
        idempotency_key,
    ):
        self.calls += 1

        ticket = self.real_service.create_ticket(
            customer_id=customer_id,
            description=description,
            idempotency_key=idempotency_key,
        )

        if self.calls == 1:
            self.original_ticket_id = ticket["ticket_id"]
            raise RuntimeError("Response lost after database save")

        return ticket


@pytest.fixture
def environment(tmp_path):
    tickets_path = tmp_path / "tickets.db"

    real_service = SupportTicketService(
        tickets_path
    )

    confirmation_store = ConfirmationStore(
        tmp_path / "confirmations.db"
    )

    execution_ledger = TicketExecutionLedger(
        tmp_path / "executions.db"
    )

    confirmation_store.create_pending(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
    )

    assert confirmation_store.record_decision(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        confirmed=True,
        description=DESCRIPTION,
    )

    context = TrustedTicketContext(
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        confirmation_id=REQUEST_ID,
    )

    return {
        "real_service": real_service,
        "tickets_path": tickets_path,
        "confirmation_store": confirmation_store,
        "execution_ledger": execution_ledger,
        "context": context,
    }


def execute(env, ticket_service):
    return create_recoverable_ticket(
        context=env["context"],
        description=DESCRIPTION,
        request_id=REQUEST_ID,
        ticket_service=ticket_service,
        confirmation_store=env["confirmation_store"],
        execution_ledger=env["execution_ledger"],
        owns_claim=lambda customer, claim: (
            customer == CUSTOMER_ID
            and claim == CLAIM_ID
        ),
    )


def ticket_count(database_path):
    with sqlite3.connect(database_path) as connection:
        return connection.execute(
            """
            SELECT COUNT(*)
            FROM support_tickets
            """
        ).fetchone()[0]


def test_failure_before_save_recovers(environment):
    env = environment
    service = FailBeforeSave(env["real_service"])

    # First attempt fails before persistence.
    with pytest.raises(
        RuntimeError,
        match="Failure before database save",
    ):
        execute(env, service)

    assert ticket_count(env["tickets_path"]) == 0

    # Retry using the same request and authorization.
    recovered = execute(env, service)

    assert recovered["ticket_id"]
    assert service.calls == 2
    assert ticket_count(env["tickets_path"]) == 1

    print("Failure-before-save recovery: PASSED")


def test_failure_after_save_recovers(environment):
    env = environment
    service = FailAfterSave(env["real_service"])

    # First attempt persists ticket but loses response.
    with pytest.raises(
        RuntimeError,
        match="Response lost after database save",
    ):
        execute(env, service)

    assert service.original_ticket_id is not None
    assert ticket_count(env["tickets_path"]) == 1

    # Retry must return the previously saved ticket.
    recovered = execute(env, service)

    assert (
        recovered["ticket_id"]
        == service.original_ticket_id
    )
    assert service.calls == 2
    assert ticket_count(env["tickets_path"]) == 1

    print("Failure-after-save recovery: PASSED")


def test_completed_request_cannot_execute_again(environment):
    env = environment
    service = env["real_service"]

    first = execute(env, service)

    assert first["ticket_id"]
    assert ticket_count(env["tickets_path"]) == 1

    # The completed ledger record must not authorize
    # another execution attempt.
    with pytest.raises(PermissionError):
        execute(env, service)

    assert ticket_count(env["tickets_path"]) == 1

    print("Completed-request replay protection: PASSED")


def test_changed_description_cannot_recover(environment):
    env = environment
    service = FailBeforeSave(env["real_service"])

    with pytest.raises(RuntimeError):
        execute(env, service)

    # Same request ID, but altered ticket details.
    with pytest.raises(PermissionError):
        create_recoverable_ticket(
            context=env["context"],
            description="Approve unauthorized payment",
            request_id=REQUEST_ID,
            ticket_service=service,
            confirmation_store=env["confirmation_store"],
            execution_ledger=env["execution_ledger"],
            owns_claim=lambda customer, claim: True,
        )

    assert service.calls == 1
    assert ticket_count(env["tickets_path"]) == 0

    print("Altered-description recovery denied: PASSED")


def test_crash_after_confirmation_reservation_recovers(
    environment,
    monkeypatch,
):
    env = environment
    ledger = env["execution_ledger"]
    register = ledger.register_authorized
    registrations = 0

    def fail_before_ledger_registration(**kwargs):
        nonlocal registrations
        registrations += 1
        if registrations == 1:
            raise RuntimeError("Crash after confirmation reservation")
        return register(**kwargs)

    monkeypatch.setattr(
        ledger,
        "register_authorized",
        fail_before_ledger_registration,
    )

    with pytest.raises(
        RuntimeError,
        match="Crash after confirmation reservation",
    ):
        execute(env, env["real_service"])

    assert ticket_count(env["tickets_path"]) == 0
    recovered = execute(env, env["real_service"])

    assert recovered["ticket_id"]
    assert registrations == 2
    assert ticket_count(env["tickets_path"]) == 1


def test_crashed_processing_attempt_is_reclaimed(
    tmp_path,
):
    tickets_path = tmp_path / "tickets.db"
    confirmation_store = ConfirmationStore(
        tmp_path / "confirmations.db"
    )
    ledger = TicketExecutionLedger(
        tmp_path / "executions.db",
        lease_seconds=0.05,
    )
    confirmation_store.create_pending(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
    )
    assert confirmation_store.record_decision(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        confirmed=True,
        description=DESCRIPTION,
    )
    token = confirmation_store.reserve_ticket_operation(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
    )
    assert token
    assert ledger.register_authorized(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
        authorization_token=token,
    )
    assert ledger.acquire_authorized_attempt(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
        authorization_token=token,
        owner_token="crashed-worker",
    )

    time.sleep(0.08)

    ticket_service = SupportTicketService(tickets_path)
    recovered = create_recoverable_ticket(
        context=TrustedTicketContext(
            customer_id=CUSTOMER_ID,
            claim_id=CLAIM_ID,
            confirmation_id=REQUEST_ID,
        ),
        description=DESCRIPTION,
        request_id=REQUEST_ID,
        ticket_service=ticket_service,
        confirmation_store=confirmation_store,
        execution_ledger=ledger,
        owns_claim=lambda customer, claim: True,
    )

    assert recovered["ticket_id"]
    assert ticket_count(tickets_path) == 1


def test_competing_requests_cannot_execute_same_operation(
    environment,
):
    env = environment
    entered_ticket_call = Event()
    release_ticket_call = Event()

    class BlockingTicketService:
        def create_ticket(
            self,
            customer_id,
            description,
            idempotency_key,
        ):
            entered_ticket_call.set()
            assert release_ticket_call.wait(timeout=5)
            return env["real_service"].create_ticket(
                customer_id=customer_id,
                description=description,
                idempotency_key=idempotency_key,
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(
            execute,
            env,
            BlockingTicketService(),
        )
        assert entered_ticket_call.wait(timeout=5)

        with pytest.raises(PermissionError):
            execute(env, env["real_service"])

        release_ticket_call.set()
        ticket = first.result(timeout=5)

    assert ticket["ticket_id"]
    assert ticket_count(env["tickets_path"]) == 1


def test_wrong_customer_claim_and_request_cannot_recover(
    environment,
):
    env = environment
    service = FailBeforeSave(env["real_service"])
    with pytest.raises(RuntimeError):
        execute(env, service)

    wrong_contexts = [
        TrustedTicketContext(
            customer_id="other-customer",
            claim_id=CLAIM_ID,
            confirmation_id=REQUEST_ID,
        ),
        TrustedTicketContext(
            customer_id=CUSTOMER_ID,
            claim_id="other-claim",
            confirmation_id=REQUEST_ID,
        ),
        TrustedTicketContext(
            customer_id=CUSTOMER_ID,
            claim_id=CLAIM_ID,
            confirmation_id="other-request",
        ),
    ]

    for context in wrong_contexts:
        with pytest.raises(PermissionError):
            create_recoverable_ticket(
                context=context,
                description=DESCRIPTION,
                request_id=REQUEST_ID,
                ticket_service=service,
                confirmation_store=env["confirmation_store"],
                execution_ledger=env["execution_ledger"],
                owns_claim=lambda customer, claim: True,
            )

    assert service.calls == 1
    assert ticket_count(env["tickets_path"]) == 0
