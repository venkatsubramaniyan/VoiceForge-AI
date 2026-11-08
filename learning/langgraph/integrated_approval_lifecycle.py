
import argparse
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


DATA_DIR = Path("learning/langgraph")
CHECKPOINT_DB = DATA_DIR / "lifecycle_checkpoints.db"
DECISION_DB = DATA_DIR / "lifecycle_decisions.db"

DECISIONS = ("approve", "reject", "expire", "cancel")

OUTCOMES = {
    "approve": "approved",
    "reject": "rejected",
    "expire": "expired",
    "cancel": "cancelled",
}


class ApprovalState(TypedDict):
    customer_id: str
    issue: str
    status: str
    decision: str


def prepare_request(state: ApprovalState) -> dict:
    print("NODE: prepare_request")
    return {"status": "awaiting_approval"}


def request_decision(state: ApprovalState) -> dict:
    print("NODE: request_decision")

    decision = interrupt({
        "message": "Approval lifecycle decision required",
        "customer_id": state["customer_id"],
        "issue": state["issue"],
    })

    if decision not in DECISIONS:
        raise ValueError("Invalid lifecycle decision")

    return {"decision": decision}


def finalize_request(state: ApprovalState) -> dict:
    print("NODE: finalize_request")

    return {"status": OUTCOMES[state["decision"]]}


def build_graph(checkpointer):
    builder = StateGraph(ApprovalState)

    builder.add_node("prepare_request", prepare_request)
    builder.add_node("request_decision", request_decision)
    builder.add_node("finalize_request", finalize_request)

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "request_decision")
    builder.add_edge("request_decision", "finalize_request")
    builder.add_edge("finalize_request", END)

    return builder.compile(checkpointer=checkpointer)


def initialize_database(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_lifecycle (
            workflow_id TEXT PRIMARY KEY,
            processing_status TEXT NOT NULL,
            decision TEXT,
            deadline_epoch INTEGER NOT NULL,
            completed_at_utc TEXT
        )
    """)
    conn.commit()


def get_config(workflow_id):
    return {
        "configurable": {
            "thread_id": workflow_id
        }
    }


def start_workflow(graph, conn, workflow_id, ttl_seconds):
    if ttl_seconds < 0:
        raise ValueError("TTL cannot be negative")

    config = get_config(workflow_id)

    if graph.get_state(config).values:
        raise RuntimeError("Workflow already exists")

    now = datetime.now(timezone.utc)
    deadline = now + timedelta(seconds=ttl_seconds)

    conn.execute(
        """
        INSERT INTO approval_lifecycle (
            workflow_id, processing_status, deadline_epoch
        )
        VALUES (?, 'pending', ?)
        """,
        (workflow_id, int(deadline.timestamp())),
    )
    conn.commit()

    result = graph.invoke(
        {
            "customer_id": "customer_101",
            "issue": "Claim pending for 20 days",
            "status": "new",
            "decision": "",
        },
        config=config,
    )

    assert "__interrupt__" in result

    print("Workflow ID:", workflow_id)
    print("Deadline UTC:", deadline.isoformat())
    print("Database status: pending")
    print("Next nodes:", graph.get_state(config).next)
    print("WORKFLOW START: PASSED")


def claim_decision(graph, conn, workflow_id, decision):
    if decision not in DECISIONS:
        raise ValueError("Invalid decision")

    config = get_config(workflow_id)
    snapshot = graph.get_state(config)

    if not any(task.interrupts for task in snapshot.tasks):
        raise RuntimeError("Workflow is not awaiting a decision")

    conn.execute("BEGIN IMMEDIATE")

    try:
        # SQLite supplies the clock while holding the write lock.
        now_epoch = int(conn.execute(
            "SELECT strftime('%s', 'now')"
        ).fetchone()[0])

        if decision == "expire":
            deadline_condition = "deadline_epoch <= ?"
        else:
            deadline_condition = (
                "deadline_epoch > ?"
                if decision in ("approve", "reject")
                else "1 = 1"
            )

        parameters = [
            decision,
            workflow_id,
        ]

        if decision != "cancel":
            parameters.append(now_epoch)

        cursor = conn.execute(
            f"""
            UPDATE approval_lifecycle
            SET processing_status = 'claimed',
                decision = ?
            WHERE workflow_id = ?
              AND processing_status = 'pending'
              AND {deadline_condition}
            """,
            parameters,
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Decision rejected: already claimed, "
                "completed, or deadline condition not met"
            )

        conn.commit()

    except Exception:
        conn.rollback()
        raise

    print("Decision claimed:", decision)
    print("Database status: claimed")
    print("LangGraph has not resumed yet")


def recover_workflow(graph, conn, workflow_id):
    row = conn.execute(
        """
        SELECT processing_status, decision
        FROM approval_lifecycle
        WHERE workflow_id = ?
        """,
        (workflow_id,),
    ).fetchone()

    if row is None:
        raise RuntimeError("Workflow not found")

    processing_status, decision = row

    if processing_status == "completed":
        print("Already completed. No replay required.")
        return

    if processing_status != "claimed":
        raise RuntimeError(
            "No claimed decision available for recovery"
        )

    if decision not in DECISIONS:
        raise RuntimeError("Invalid stored decision")

    config = get_config(workflow_id)
    snapshot = graph.get_state(config)
    expected_status = OUTCOMES[decision]

    if any(task.interrupts for task in snapshot.tasks):
        print("Resuming saved LangGraph workflow")

        result = graph.invoke(
            Command(resume=decision),
            config=config,
        )

        if result["status"] != expected_status:
            raise RuntimeError("Unexpected workflow outcome")

    elif snapshot.next == ():
        if snapshot.values.get("status") != expected_status:
            raise RuntimeError(
                "Checkpoint and decision do not match"
            )

        print("LangGraph already reached END")

    else:
        raise RuntimeError(
            "Workflow is in an unexpected recovery state"
        )

    final_snapshot = graph.get_state(config)

    if (
        final_snapshot.next != ()
        or final_snapshot.values.get("status")
        != expected_status
    ):
        raise RuntimeError("Workflow not fully completed")

    cursor = conn.execute(
        """
        UPDATE approval_lifecycle
        SET processing_status = 'completed',
            completed_at_utc = ?
        WHERE workflow_id = ?
          AND processing_status = 'claimed'
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            workflow_id,
        ),
    )
    conn.commit()

    if cursor.rowcount != 1:
        raise RuntimeError("Unable to finalize decision record")

    print("Final outcome:", expected_status)
    print("Database status: completed")
    print("Next nodes:", final_snapshot.next)
    print("LIFECYCLE RECOVERY: PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "claim", "recover"],
    )

    parser.add_argument("--workflow-id", required=True)

    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=3600,
    )

    parser.add_argument(
        "--decision",
        choices=DECISIONS,
    )

    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with (
        SqliteSaver.from_conn_string(
            str(CHECKPOINT_DB)
        ) as saver,
        sqlite3.connect(
            DECISION_DB,
            timeout=10,
        ) as conn,
    ):
        initialize_database(conn)
        graph = build_graph(saver)

        if args.mode == "start":
            start_workflow(
                graph,
                conn,
                args.workflow_id,
                args.ttl_seconds,
            )

        elif args.mode == "claim":
            if args.decision is None:
                parser.error(
                    "--decision is required for claim"
                )

            claim_decision(
                graph,
                conn,
                args.workflow_id,
                args.decision,
            )

        elif args.mode == "recover":
            recover_workflow(
                graph,
                conn,
                args.workflow_id,
            )


if __name__ == "__main__":
    main()
