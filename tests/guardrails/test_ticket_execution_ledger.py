
import sqlite3
import time

import pytest

from voiceforge.guardrails.ticket_execution_ledger import (
    TicketExecutionLedger,
)


REQUEST_ID = "request-001"
CUSTOMER_ID = "customer-101"
CLAIM_ID = "CLM-2026-1045"
DESCRIPTION = "Complaint about claim settlement"
AUTHORIZATION_TOKEN = "private-authorization-token"


@pytest.fixture
def ledger(tmp_path):
    return TicketExecutionLedger(
        tmp_path / "ticket_execution.db"
    )


def register_request(ledger):
    ledger.register(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
    )


def begin_request(ledger, **overrides):
    values = {
        "request_id": REQUEST_ID,
        "customer_id": CUSTOMER_ID,
        "claim_id": CLAIM_ID,
        "description": DESCRIPTION,
        "authorization_token": AUTHORIZATION_TOKEN,
        "owner_token": "begin-worker",
    }
    values.update(overrides)
    return ledger.begin_attempt(**values)


def register_authorized(ledger):
    assert ledger.register_authorized(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
        authorization_token=AUTHORIZATION_TOKEN,
    )


def acquire(ledger, owner_token):
    return ledger.acquire_authorized_attempt(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
        authorization_token=AUTHORIZATION_TOKEN,
        owner_token=owner_token,
    )


def test_unconfirmed_ready_request_cannot_begin(ledger):
    register_request(ledger)

    assert begin_request(ledger) is False


def test_authorized_registered_request_can_begin(ledger):
    register_authorized(ledger)

    assert begin_request(ledger) is True


def test_unregistered_request_cannot_begin(ledger):
    assert begin_request(ledger) is False


def test_duplicate_execution_blocked(ledger):
    register_authorized(ledger)

    assert begin_request(ledger) is True
    assert begin_request(ledger) is False


def test_wrong_customer_blocked(ledger):
    register_authorized(ledger)

    assert begin_request(
        ledger,
        customer_id="different-customer",
    ) is False


def test_wrong_claim_blocked(ledger):
    register_authorized(ledger)

    assert begin_request(
        ledger,
        claim_id="different-claim",
    ) is False


def test_altered_description_blocked(ledger):
    register_authorized(ledger)

    assert begin_request(
        ledger,
        description="Approve payment of 100000",
    ) is False


def test_failure_can_enter_recovery(ledger):
    register_authorized(ledger)
    assert begin_request(ledger)

    assert ledger.mark_recovery_required(
        REQUEST_ID,
        "begin-worker",
    ) is True

    assert begin_request(ledger) is True


def test_completed_request_cannot_restart(ledger):
    register_authorized(ledger)
    assert begin_request(ledger)

    assert ledger.mark_completed(
        request_id=REQUEST_ID,
        ticket_id="TKT-001",
        owner_token="begin-worker",
    ) is True

    assert acquire(ledger, "worker-two") is False


def test_completion_requires_processing_state(ledger):
    register_request(ledger)

    assert ledger.mark_completed(
        request_id=REQUEST_ID,
        ticket_id="TKT-001",
    ) is False


def test_duplicate_registration_rejected(ledger):
    register_request(ledger)

    with pytest.raises(Exception):
        register_request(ledger)


def test_stale_owner_cannot_complete_or_release_reclaimed_operation(
    tmp_path,
):
    ledger = TicketExecutionLedger(
        tmp_path / "short-lease.db",
        lease_seconds=0.05,
    )
    register_authorized(ledger)
    assert acquire(ledger, "stale-owner")

    time.sleep(0.08)
    assert acquire(ledger, "current-owner")

    assert ledger.mark_completed(
        request_id=REQUEST_ID,
        ticket_id="TKT-STALE",
        owner_token="stale-owner",
    ) is False
    assert ledger.mark_recovery_required(
        REQUEST_ID,
        "stale-owner",
    ) is False
    assert ledger.mark_completed(
        request_id=REQUEST_ID,
        ticket_id="TKT-CURRENT",
        owner_token="current-owner",
    ) is True


def test_active_owner_cannot_be_acquired_by_competing_worker(ledger):
    register_authorized(ledger)

    assert acquire(ledger, "worker-one")
    assert acquire(ledger, "worker-two") is False
    assert ledger.renew_lease(
        request_id=REQUEST_ID,
        owner_token="worker-one",
    )


def test_legacy_ledger_schema_migrates_without_losing_ready_record(
    tmp_path,
):
    database_path = tmp_path / "legacy-ledger.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE ticket_execution_ledger (
                request_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                description_digest TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (
                        status IN (
                            'ready',
                            'processing',
                            'recovery_required',
                            'completed'
                        )
                    ),
                ticket_id TEXT
            )
            """
        )
        connection.execute(
            """
            INSERT INTO ticket_execution_ledger
            VALUES (?, ?, ?, ?, 'ready', NULL)
            """,
            (
                REQUEST_ID,
                CUSTOMER_ID,
                CLAIM_ID,
                ledger_digest(DESCRIPTION),
            ),
        )

    migrated = TicketExecutionLedger(database_path)

    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT request_id, status
            FROM ticket_execution_ledger
            """
        ).fetchone()
        columns = {
            column[1]
            for column in connection.execute(
                "PRAGMA table_info(ticket_execution_ledger)"
            )
        }

    assert row == (REQUEST_ID, "ready")
    assert {
        "authorization_token",
        "owner_token",
        "lease_expires_at",
        "attempt_generation",
    }.issubset(columns)
    assert migrated.acquire_authorized_attempt(
        request_id=REQUEST_ID,
        customer_id=CUSTOMER_ID,
        claim_id=CLAIM_ID,
        description=DESCRIPTION,
        authorization_token=AUTHORIZATION_TOKEN,
        owner_token="no-confirmation",
    ) is False


def ledger_digest(description):
    import hashlib

    return hashlib.sha256(
        description.encode("utf-8")
    ).hexdigest()
