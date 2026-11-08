
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


DB_PATH = Path("learning/langgraph/atomic_approval.db")
WORKFLOW_ID = "atomic-claim-demo-101"

start_barrier = threading.Barrier(2)


def initialize_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                workflow_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                claimed_by TEXT
            )
        """)

        # Reset this learning-only workflow.
        conn.execute(
            "DELETE FROM approvals WHERE workflow_id = ?",
            (WORKFLOW_ID,),
        )

        conn.execute(
            """
            INSERT INTO approvals (
                workflow_id, status, claimed_by
            )
            VALUES (?, 'pending', NULL)
            """,
            (WORKFLOW_ID,),
        )


def claim_approval(supervisor_id: str) -> bool:
    # Both supervisors attempt the operation together.
    start_barrier.wait(timeout=10)

    # Each request uses its own SQLite connection.
    with sqlite3.connect(
        DB_PATH,
        timeout=10,
    ) as conn:

        conn.execute("BEGIN IMMEDIATE")

        # Atomic conditional update:
        # only a PENDING approval can be claimed.
        cursor = conn.execute(
            """
            UPDATE approvals
            SET status = 'claimed',
                claimed_by = ?
            WHERE workflow_id = ?
              AND status = 'pending'
            """,
            (supervisor_id, WORKFLOW_ID),
        )

        success = cursor.rowcount == 1

        if success:
            print(f"{supervisor_id}: APPROVAL CLAIMED")
        else:
            print(f"{supervisor_id}: CLAIM REJECTED")

        return success


def main():
    initialize_database()

    print("\n--- CONCURRENT APPROVAL TEST ---")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(claim_approval, "supervisor_a"),
            executor.submit(claim_approval, "supervisor_b"),
        ]

        results = [
            future.result()
            for future in futures
        ]

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT status, claimed_by
            FROM approvals
            WHERE workflow_id = ?
            """,
            (WORKFLOW_ID,),
        ).fetchone()

    print("\n--- FINAL RESULTS ---")
    print("Successful claims:", sum(results))
    print("Rejected claims:", len(results) - sum(results))
    print("Database state:", row)

    assert sum(results) == 1
    assert row[0] == "claimed"
    assert row[1] in {"supervisor_a", "supervisor_b"}

    print("\nATOMIC APPROVAL TEST: PASSED")


if __name__ == "__main__":
    main()
