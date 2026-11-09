import hashlib
import secrets
import sqlite3
from pathlib import Path


TICKET_CREATE_ACTION = "support_ticket.create"


class ConfirmationStore:
    """
    SQLite-backed confirmations bound to one exact ticket operation.

    Caller responsibilities:
    - Authenticate the customer.
    - Verify claim ownership.
    - Obtain approval for the exact description shown to the customer.
    - Never derive trusted identity from LLM output.
    """

    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _description_digest(description: str) -> str:
        return hashlib.sha256(
            description.encode("utf-8")
        ).hexdigest()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS confirmations (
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
                        ),
                    approved_description_digest TEXT,
                    authorization_token TEXT
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(confirmations)"
                )
            }
            if "approved_description_digest" not in columns:
                connection.execute(
                    """
                    ALTER TABLE confirmations
                    ADD COLUMN approved_description_digest TEXT
                    """
                )
            if "authorization_token" not in columns:
                connection.execute(
                    """
                    ALTER TABLE confirmations
                    ADD COLUMN authorization_token TEXT
                    """
                )

    def create_pending(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        action: str = TICKET_CREATE_ACTION,
        description: str | None = None,
    ) -> None:
        values = (
            request_id,
            customer_id,
            claim_id,
            action,
        )

        if not all(value.strip() for value in values):
            raise ValueError(
                "All confirmation identifiers are required."
            )
        if description is not None and not description.strip():
            raise ValueError(
                "Approved ticket description cannot be empty."
            )

        digest = (
            self._description_digest(description)
            if description is not None
            else None
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO confirmations (
                    request_id,
                    customer_id,
                    claim_id,
                    action,
                    status,
                    approved_description_digest
                )
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (
                    request_id,
                    customer_id,
                    claim_id,
                    action,
                    digest,
                ),
            )

    def record_decision(
        self,
        *,
        request_id: str,
        customer_id: str,
        confirmed: bool,
        description: str | None = None,
    ) -> bool:
        """
        Record a customer's decision for the operation they were shown.

        The trusted caller should pass the displayed description here or
        bind it when creating the pending confirmation.
        """

        if not isinstance(confirmed, bool):
            raise ValueError(
                "Confirmation decision must be boolean."
            )
        if description is not None and not description.strip():
            raise ValueError(
                "Approved ticket description cannot be empty."
            )

        digest = (
            self._description_digest(description)
            if description is not None
            else None
        )
        new_status = "confirmed" if confirmed else "declined"

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE confirmations
                SET status = ?,
                    approved_description_digest =
                        COALESCE(
                            approved_description_digest,
                            ?
                        )
                WHERE request_id = ?
                  AND customer_id = ?
                  AND status = 'pending'
                  AND (
                      ? IS NULL
                      OR approved_description_digest IS NULL
                      OR approved_description_digest = ?
                  )
                """,
                (
                    new_status,
                    digest,
                    request_id,
                    customer_id,
                    digest,
                    digest,
                ),
            )

            return cursor.rowcount == 1

    def reserve_ticket_operation(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
        action: str = TICKET_CREATE_ACTION,
    ) -> str | None:
        """
        Durably consume approval and retain proof for crash reconciliation.

        Repeated calls return the same private token only when every
        approved operation detail matches exactly.
        """

        if not all(
            value.strip()
            for value in (
                request_id,
                customer_id,
                claim_id,
                description,
                action,
            )
        ):
            raise ValueError(
                "All authorized operation details are required."
            )

        digest = self._description_digest(description)
        new_token = secrets.token_urlsafe(32)

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT customer_id,
                       claim_id,
                       action,
                       status,
                       approved_description_digest,
                       authorization_token
                FROM confirmations
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()

            if (
                row is None
                or row["customer_id"] != customer_id
                or row["claim_id"] != claim_id
                or row["action"] != action
                or row["approved_description_digest"] != digest
            ):
                return None

            if row["status"] == "confirmed":
                cursor = connection.execute(
                    """
                    UPDATE confirmations
                    SET status = 'consumed',
                        authorization_token = ?
                    WHERE request_id = ?
                      AND status = 'confirmed'
                    """,
                    (new_token, request_id),
                )
                if cursor.rowcount != 1:
                    return None
                return new_token

            if (
                row["status"] == "consumed"
                and row["authorization_token"]
            ):
                return row["authorization_token"]

            return None

    def consume_confirmation(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        action: str = TICKET_CREATE_ACTION,
        description: str | None = None,
    ) -> bool:
        """
        Consume approval once.

        Passing a description enforces the recorded digest. The legacy
        unbound form remains available for non-ticket confirmation tests,
        but cannot produce a recoverable-operation authorization token.
        """

        with self._connect() as connection:
            if description is None:
                cursor = connection.execute(
                    """
                    UPDATE confirmations
                    SET status = 'consumed'
                    WHERE request_id = ?
                      AND customer_id = ?
                      AND claim_id = ?
                      AND action = ?
                      AND status = 'confirmed'
                    """,
                    (
                        request_id,
                        customer_id,
                        claim_id,
                        action,
                    ),
                )
            else:
                digest = self._description_digest(description)
                cursor = connection.execute(
                    """
                    UPDATE confirmations
                    SET status = 'consumed'
                    WHERE request_id = ?
                      AND customer_id = ?
                      AND claim_id = ?
                      AND action = ?
                      AND approved_description_digest = ?
                      AND status = 'confirmed'
                    """,
                    (
                        request_id,
                        customer_id,
                        claim_id,
                        action,
                        digest,
                    ),
                )

            return cursor.rowcount == 1
