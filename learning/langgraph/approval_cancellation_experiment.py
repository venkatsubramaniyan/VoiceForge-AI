
import sqlite3
from pathlib import Path


DB_PATH = Path("learning/langgraph/approval_cancellation.db")
WORKFLOW_ID = "cancellation-demo-101"


def initialize_database() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                workflow_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            )
        """)

        # Reset the learning-only workflow.
        connection.execute(
            "DELETE FROM approvals WHERE workflow_id = ?",
            (WORKFLOW_ID,),
        )

        connection.execute(
            """
            INSERT INTO approvals (workflow_id, status)
            VALUES (?, 'pending')
            """,
            (WORKFLOW_ID,),
        )


def change_status(new_status: str) -> bool:
    if new_status not in {"approved", "cancelled"}:
        raise ValueError("Invalid status transition")

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute(
            """
            UPDATE approvals
            SET status = ?
            WHERE workflow_id = ?
              AND status = 'pending'
            """,
            (new_status, WORKFLOW_ID),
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
    print("\n--- TEST 1: CANCEL PENDING REQUEST ---")

    initialize_database()

    assert change_status("cancelled")
    assert get_status() == "cancelled"

    print("Cancellation successful")
    print("Status:", get_status())

    print("\n--- TEST 2: APPROVE CANCELLED REQUEST ---")

    assert not change_status("approved")
    assert get_status() == "cancelled"

    print("Approval rejected: request cancelled")

    print("\n--- TEST 3: CANCEL APPROVED REQUEST ---")

    initialize_database()

    assert change_status("approved")
    assert get_status() == "approved"

    assert not change_status("cancelled")
    assert get_status() == "approved"

    print("Cancellation rejected: request already approved")

    print("\nAPPROVAL CANCELLATION TEST: PASSED")


if __name__ == "__main__":
    main()
