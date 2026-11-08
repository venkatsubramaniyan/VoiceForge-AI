
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


DB_PATH = Path("learning/langgraph/approval_expiration.db")
WORKFLOW_ID = "expiration-demo-101"


def initialize_database(deadline: datetime) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                workflow_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                deadline_utc TEXT NOT NULL
            )
        """)

        # Reset this learning-only test workflow.
        connection.execute(
            "DELETE FROM approvals WHERE workflow_id = ?",
            (WORKFLOW_ID,),
        )

        connection.execute(
            """
            INSERT INTO approvals (
                workflow_id, status, deadline_utc
            )
            VALUES (?, 'pending', ?)
            """,
            (WORKFLOW_ID, deadline.isoformat()),
        )


def approve_workflow(current_time: datetime) -> bool:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute(
            """
            UPDATE approvals
            SET status = 'approved'
            WHERE workflow_id = ?
              AND status = 'pending'
              AND deadline_utc > ?
            """,
            (WORKFLOW_ID, current_time.isoformat()),
        )

        return cursor.rowcount == 1


def expire_workflow(current_time: datetime) -> bool:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute(
            """
            UPDATE approvals
            SET status = 'expired'
            WHERE workflow_id = ?
              AND status = 'pending'
              AND deadline_utc <= ?
            """,
            (WORKFLOW_ID, current_time.isoformat()),
        )

        return cursor.rowcount == 1


def get_status() -> str:
    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            """
            SELECT status
            FROM approvals
            WHERE workflow_id = ?
            """,
            (WORKFLOW_ID,),
        ).fetchone()

        if row is None:
            raise RuntimeError("Workflow not found")

        return row[0]


def main() -> None:
    # Fixed UTC times make the test deterministic.
    start_time = datetime(
        2026, 11, 8, 10, 0, tzinfo=timezone.utc
    )

    deadline = start_time + timedelta(hours=24)

    print("\n--- TEST 1: APPROVAL BEFORE DEADLINE ---")

    initialize_database(deadline)

    before_deadline = deadline - timedelta(minutes=5)

    assert approve_workflow(before_deadline)
    assert get_status() == "approved"

    print("Approval accepted")
    print("Status:", get_status())

    print("\n--- TEST 2: APPROVAL AFTER DEADLINE ---")

    initialize_database(deadline)

    after_deadline = deadline + timedelta(minutes=5)

    assert not approve_workflow(after_deadline)

    print("Late approval rejected")

    assert expire_workflow(after_deadline)
    assert get_status() == "expired"

    print("Status:", get_status())

    print("\n--- TEST 3: APPROVE EXPIRED WORKFLOW ---")

    assert not approve_workflow(after_deadline)
    assert get_status() == "expired"

    print("Approval rejected: workflow already expired")

    print("\nAPPROVAL EXPIRATION TEST: PASSED")


if __name__ == "__main__":
    main()
