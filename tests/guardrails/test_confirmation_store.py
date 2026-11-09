
import sqlite3

import pytest

from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
    TICKET_CREATE_ACTION,
)


@pytest.fixture
def store(tmp_path):
    return ConfirmationStore(
        tmp_path / "confirmations.db"
    )


def create_pending(
    store,
    request_id="request-001",
    customer_id="customer-101",
    claim_id="CLM-2026-1045",
):
    store.create_pending(
        request_id=request_id,
        customer_id=customer_id,
        claim_id=claim_id,
        action=TICKET_CREATE_ACTION,
    )


def test_create_pending_confirmation(store):
    create_pending(store)

    # Pending confirmation cannot be consumed.
    result = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
    )

    assert result is False


def test_correct_customer_approves(store):
    create_pending(store)

    result = store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
    )

    assert result is True


def test_wrong_customer_cannot_approve(store):
    create_pending(store)

    result = store.record_decision(
        request_id="request-001",
        customer_id="customer-999",
        confirmed=True,
    )

    assert result is False


def test_wrong_claim_cannot_consume(store):
    create_pending(store)

    store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
    )

    result = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-WRONG",
    )

    assert result is False


def test_correct_confirmation_consumed(store):
    create_pending(store)

    store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
    )

    result = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
    )

    assert result is True


def test_consumed_confirmation_cannot_be_reused(store):
    create_pending(store)

    store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
    )

    first = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
    )

    second = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
    )

    assert first is True
    assert second is False


def test_declined_confirmation_cannot_be_consumed(store):
    create_pending(store)

    decision = store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=False,
    )

    consumed = store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
    )

    assert decision is True
    assert consumed is False


def test_approval_is_bound_to_exact_ticket_description(store):
    store.create_pending(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Claim settlement complaint",
    )

    assert store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
    )

    assert not store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Approve a different payment",
    )
    assert store.consume_confirmation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Claim settlement complaint",
    )


def test_reservation_replay_requires_identical_details(store):
    create_pending(store)
    assert store.record_decision(
        request_id="request-001",
        customer_id="customer-101",
        confirmed=True,
        description="Claim settlement complaint",
    )

    token = store.reserve_ticket_operation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Claim settlement complaint",
    )

    assert token
    assert store.reserve_ticket_operation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Claim settlement complaint",
    ) == token
    assert store.reserve_ticket_operation(
        request_id="request-001",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Modified complaint",
    ) is None


def test_old_confirmation_schema_is_migrated_without_data_loss(
    tmp_path,
):
    database_path = tmp_path / "legacy-confirmations.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE confirmations (
                request_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                action TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (
                        status IN (
                            'pending',
                            'confirmed',
                            'declined',
                            'consumed'
                        )
                    )
            )
            """
        )
        connection.execute(
            """
            INSERT INTO confirmations
            VALUES (
                'legacy-request',
                'customer-101',
                'CLM-2026-1045',
                ?,
                'confirmed'
            )
            """,
            (TICKET_CREATE_ACTION,),
        )

    migrated = ConfirmationStore(database_path)

    assert migrated.reserve_ticket_operation(
        request_id="legacy-request",
        customer_id="customer-101",
        claim_id="CLM-2026-1045",
        description="Legacy confirmation is unbound",
    ) is None

    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT status
            FROM confirmations
            WHERE request_id = 'legacy-request'
            """
        ).fetchone()
        columns = {
            column[1]
            for column in connection.execute(
                "PRAGMA table_info(confirmations)"
            )
        }

    assert row == ("confirmed",)
    assert "approved_description_digest" in columns
    assert "authorization_token" in columns
