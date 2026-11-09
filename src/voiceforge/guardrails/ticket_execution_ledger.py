import hashlib
import sqlite3
import time
from pathlib import Path


class TicketExecutionLedger:
    """
    Persistent ticket-operation state with leased execution ownership.

    A ledger entry is not authorization. Ticket execution must present the
    durable authorization token returned by ConfirmationStore.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        lease_seconds: float = 60.0,
    ):
        if lease_seconds <= 0:
            raise ValueError("Execution lease must be positive.")

        self.database_path = str(database_path)
        self.lease_seconds = lease_seconds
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
                CREATE TABLE IF NOT EXISTS
                ticket_execution_ledger (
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
                    ticket_id TEXT,
                    authorization_token TEXT,
                    owner_token TEXT,
                    lease_expires_at REAL,
                    attempt_generation INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(ticket_execution_ledger)"
                )
            }
            additions = {
                "authorization_token": "TEXT",
                "owner_token": "TEXT",
                "lease_expires_at": "REAL",
                "attempt_generation": (
                    "INTEGER NOT NULL DEFAULT 0"
                ),
            }
            for name, declaration in additions.items():
                if name not in columns:
                    connection.execute(
                        f"""
                        ALTER TABLE ticket_execution_ledger
                        ADD COLUMN {name} {declaration}
                        """
                    )

    def register(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
    ) -> None:
        """Create a non-authorizing legacy/ready record."""

        values = (
            request_id,
            customer_id,
            claim_id,
            description,
        )

        if not all(value.strip() for value in values):
            raise ValueError(
                "All ticket execution fields are required."
            )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO ticket_execution_ledger (
                    request_id,
                    customer_id,
                    claim_id,
                    description_digest,
                    status
                )
                VALUES (?, ?, ?, ?, 'ready')
                """,
                (
                    request_id,
                    customer_id,
                    claim_id,
                    self._description_digest(description),
                ),
            )

    def register_authorized(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
        authorization_token: str,
    ) -> bool:
        """
        Reconcile a durable confirmation reservation into this ledger.

        Only a matching ready record can be attached to a new authorization;
        processing/recovery/completed records require their original token.
        """

        values = (
            request_id,
            customer_id,
            claim_id,
            description,
            authorization_token,
        )
        if not all(value.strip() for value in values):
            raise ValueError(
                "All authorized execution fields are required."
            )

        digest = self._description_digest(description)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT customer_id,
                       claim_id,
                       description_digest,
                       status,
                       authorization_token
                FROM ticket_execution_ledger
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()

            if row is None:
                connection.execute(
                    """
                    INSERT INTO ticket_execution_ledger (
                        request_id,
                        customer_id,
                        claim_id,
                        description_digest,
                        status,
                        authorization_token
                    )
                    VALUES (?, ?, ?, ?, 'ready', ?)
                    """,
                    (
                        request_id,
                        customer_id,
                        claim_id,
                        digest,
                        authorization_token,
                    ),
                )
                return True

            details_match = (
                row["customer_id"] == customer_id
                and row["claim_id"] == claim_id
                and row["description_digest"] == digest
            )
            if not details_match:
                return False

            if row["authorization_token"] == authorization_token:
                return True

            if (
                row["authorization_token"] is None
                and row["status"] == "ready"
            ):
                cursor = connection.execute(
                    """
                    UPDATE ticket_execution_ledger
                    SET authorization_token = ?
                    WHERE request_id = ?
                      AND status = 'ready'
                      AND authorization_token IS NULL
                    """,
                    (authorization_token, request_id),
                )
                return cursor.rowcount == 1

            return False

    def begin_attempt(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
        authorization_token: str | None = None,
        owner_token: str | None = None,
    ) -> bool:
        """
        Compatibility entry point requiring both authorization and owner.
        """

        if not authorization_token or not owner_token:
            return False

        return self.acquire_authorized_attempt(
            request_id=request_id,
            customer_id=customer_id,
            claim_id=claim_id,
            description=description,
            authorization_token=authorization_token,
            owner_token=owner_token,
        )

    def begin_recovery_attempt(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
        authorization_token: str | None = None,
        owner_token: str | None = None,
    ) -> bool:
        """Compatibility recovery entry point requiring authorization."""

        if not authorization_token or not owner_token:
            return False

        return self.acquire_authorized_attempt(
            request_id=request_id,
            customer_id=customer_id,
            claim_id=claim_id,
            description=description,
            authorization_token=authorization_token,
            owner_token=owner_token,
        )

    def acquire_authorized_attempt(
        self,
        *,
        request_id: str,
        customer_id: str,
        claim_id: str,
        description: str,
        authorization_token: str,
        owner_token: str,
    ) -> bool:
        """Atomically acquire, or reclaim an expired, authorized attempt."""

        if not all(
            value.strip()
            for value in (
                request_id,
                customer_id,
                claim_id,
                description,
                authorization_token,
                owner_token,
            )
        ):
            raise ValueError(
                "All execution ownership fields are required."
            )

        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE ticket_execution_ledger
                SET status = 'processing',
                    owner_token = ?,
                    lease_expires_at = ?,
                    attempt_generation = attempt_generation + 1
                WHERE request_id = ?
                  AND customer_id = ?
                  AND claim_id = ?
                  AND description_digest = ?
                  AND authorization_token = ?
                  AND (
                      status IN ('ready', 'recovery_required')
                      OR (
                          status = 'processing'
                          AND lease_expires_at IS NOT NULL
                          AND lease_expires_at <= ?
                      )
                  )
                """,
                (
                    owner_token,
                    now + self.lease_seconds,
                    request_id,
                    customer_id,
                    claim_id,
                    self._description_digest(description),
                    authorization_token,
                    now,
                ),
            )

            return cursor.rowcount == 1

    def renew_lease(
        self,
        *,
        request_id: str,
        owner_token: str,
    ) -> bool:
        """Renew only a lease that is still held by this owner."""

        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE ticket_execution_ledger
                SET lease_expires_at = ?
                WHERE request_id = ?
                  AND status = 'processing'
                  AND owner_token = ?
                  AND lease_expires_at > ?
                """,
                (
                    now + self.lease_seconds,
                    request_id,
                    owner_token,
                    now,
                ),
            )

            return cursor.rowcount == 1

    def mark_recovery_required(
        self,
        request_id: str,
        owner_token: str | None = None,
    ) -> bool:
        """Release only the processing attempt held by this owner."""

        if not owner_token:
            return False

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE ticket_execution_ledger
                SET status = 'recovery_required',
                    owner_token = NULL,
                    lease_expires_at = NULL
                WHERE request_id = ?
                  AND status = 'processing'
                  AND owner_token = ?
                """,
                (request_id, owner_token),
            )

            return cursor.rowcount == 1

    def mark_completed(
        self,
        *,
        request_id: str,
        ticket_id: str,
        owner_token: str | None = None,
    ) -> bool:
        if not ticket_id.strip():
            raise ValueError("Ticket ID is required.")
        if not owner_token:
            return False

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE ticket_execution_ledger
                SET status = 'completed',
                    ticket_id = ?,
                    owner_token = NULL,
                    lease_expires_at = NULL
                WHERE request_id = ?
                  AND status = 'processing'
                  AND owner_token = ?
                """,
                (ticket_id, request_id, owner_token),
            )

            return cursor.rowcount == 1
