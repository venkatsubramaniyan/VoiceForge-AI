
import sqlite3
from pathlib import Path
from uuid import uuid4


class SupportTicketService:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    def _connect(self):
        return sqlite3.connect(
            self.database_path,
            timeout=10,
        )

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT (
                            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                        ),
                    UNIQUE(customer_id, idempotency_key)
                )
            """)

    def create_ticket(
        self,
        customer_id: str,
        description: str,
        idempotency_key: str,
    ) -> dict:
        if not all(
            value and value.strip()
            for value in (
                customer_id,
                description,
                idempotency_key,
            )
        ):
            raise ValueError(
                "Customer, description and idempotency "
                "key are required"
            )

        ticket_id = f"TKT-{uuid4().hex[:12].upper()}"

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            existing = connection.execute(
                """
                SELECT ticket_id, description
                FROM support_tickets
                WHERE customer_id = ?
                  AND idempotency_key = ?
                """,
                (customer_id, idempotency_key),
            ).fetchone()

            if existing:
                if existing[1] != description:
                    raise ValueError(
                        "Idempotency key reused with "
                        "different ticket details"
                    )

                return self.get_ticket(
                    existing[0],
                    customer_id,
                )

            connection.execute(
                """
                INSERT INTO support_tickets (
                    ticket_id,
                    customer_id,
                    description,
                    status,
                    idempotency_key
                )
                VALUES (?, ?, ?, 'open', ?)
                """,
                (
                    ticket_id,
                    customer_id,
                    description,
                    idempotency_key,
                ),
            )

        return self.get_ticket(ticket_id, customer_id)

    def get_ticket(
        self,
        ticket_id: str,
        customer_id: str,
    ) -> dict:
        if not ticket_id or not customer_id:
            raise ValueError(
                "Ticket ID and customer ID are required"
            )

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ticket_id,
                       customer_id,
                       description,
                       status,
                       created_at
                FROM support_tickets
                WHERE ticket_id = ?
                  AND customer_id = ?
                """,
                (ticket_id, customer_id),
            ).fetchone()

        if row is None:
            raise LookupError(
                "Ticket not found or access denied"
            )

        return {
            "ticket_id": row[0],
            "customer_id": row[1],
            "description": row[2],
            "status": row[3],
            "created_at": row[4],
        }
