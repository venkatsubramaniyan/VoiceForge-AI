
import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt


DATA_DIR = Path("learning/langgraph")
CHECKPOINT_DB = DATA_DIR / "recovery_checkpoints.db"
DECISION_DB = DATA_DIR / "recovery_decisions.db"

WORKFLOW_ID = "crash-recovery-demo-101"


class ApprovalState(TypedDict):
    customer_id: str
    issue: str
    status: str
    decision: str


def prepare_request(state: ApprovalState) -> dict:
    print("NODE: prepare_request")
    return {"status": "awaiting_approval"}


def request_approval(state: ApprovalState) -> dict:
    print("NODE: request_approval")

    decision = interrupt({
        "message": "Supervisor decision required",
        "issue": state["issue"],
    })

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid decision")

    return {"decision": decision}


def finish_approval(state: ApprovalState) -> dict:
    print("NODE: finish_approval")

    status = (
        "approved"
        if state["decision"] == "approve"
        else "rejected"
    )

    return {"status": status}


def build_graph(checkpointer):
    builder = StateGraph(ApprovalState)

    builder.add_node("prepare_request", prepare_request)
    builder.add_node("request_approval", request_approval)
    builder.add_node("finish_approval", finish_approval)

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "request_approval")
    builder.add_edge("request_approval", "finish_approval")
    builder.add_edge("finish_approval", END)

    return builder.compile(checkpointer=checkpointer)


def initialize_decision_database(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS approval_decisions (
            workflow_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            claimed_by TEXT,
            decision TEXT,
            claimed_at_utc TEXT,
            completed_at_utc TEXT
        )
    """)
    connection.commit()


def start_workflow(graph, config, connection):
    snapshot = graph.get_state(config)

    if snapshot.values:
        raise RuntimeError(
            "Workflow checkpoint already exists. "
            "Do not restart an existing workflow."
        )

    connection.execute("BEGIN IMMEDIATE")

    try:
        existing = connection.execute(
            """
            SELECT workflow_id
            FROM approval_decisions
            WHERE workflow_id = ?
            """,
            (WORKFLOW_ID,),
        ).fetchone()

        if existing:
            raise RuntimeError(
                "Decision record already exists."
            )

        connection.execute(
            """
            INSERT INTO approval_decisions (
                workflow_id, status
            )
            VALUES (?, 'pending')
            """,
            (WORKFLOW_ID,),
        )
        connection.commit()

    except Exception:
        connection.rollback()
        raise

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

    print("Workflow paused successfully")
    print("Next nodes:", graph.get_state(config).next)


def claim_decision(connection, graph, config):
    snapshot = graph.get_state(config)

    if not any(task.interrupts for task in snapshot.tasks):
        raise RuntimeError(
            "Workflow is not awaiting approval"
        )

    # Learning-only supervisor identity.
    supervisor_id = "supervisor_a"
    decision = "approve"

    connection.execute("BEGIN IMMEDIATE")

    try:
        cursor = connection.execute(
            """
            UPDATE approval_decisions
            SET status = 'claimed',
                claimed_by = ?,
                decision = ?,
                claimed_at_utc = ?
            WHERE workflow_id = ?
              AND status = 'pending'
            """,
            (
                supervisor_id,
                decision,
                datetime.now(timezone.utc).isoformat(),
                WORKFLOW_ID,
            ),
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Approval already claimed or completed"
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    print("Supervisor:", supervisor_id)
    print("Decision:", decision)
    print("Database status: claimed")
    print("Decision committed successfully")

    print("\n--- SIMULATED APPLICATION CRASH ---")
    print("Process ends WITHOUT resuming LangGraph")


def recover_workflow(graph, config, connection):
    row = connection.execute(
        """
        SELECT status, decision
        FROM approval_decisions
        WHERE workflow_id = ?
        """,
        (WORKFLOW_ID,),
    ).fetchone()

    if row is None:
        raise RuntimeError("Workflow decision not found")

    status, decision = row

    print("Saved decision status:", status)

    if status == "completed":
        print("Already completed. No replay needed.")
        return

    if status != "claimed":
        raise RuntimeError(
            "Workflow has no claimed decision to recover"
        )

    if decision not in ("approve", "reject"):
        raise RuntimeError("Invalid saved decision")

    snapshot = graph.get_state(config)

    expected_status = (
        "approved" if decision == "approve"
        else "rejected"
    )

    if snapshot.next == ():
        # Recovery from a crash after LangGraph completed
        # but before the decision row was marked completed.
        if snapshot.values.get("status") != expected_status:
            raise RuntimeError(
                "Checkpoint and decision disagree"
            )

        print("LangGraph already completed previously")

    elif any(task.interrupts for task in snapshot.tasks):
        print("Resuming LangGraph from saved checkpoint")

        result = graph.invoke(
            Command(resume=decision),
            config=config,
        )

        if result["status"] != expected_status:
            raise RuntimeError("Unexpected graph result")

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
        raise RuntimeError(
            "Workflow did not finish successfully"
        )

    connection.execute(
        """
        UPDATE approval_decisions
        SET status = 'completed',
            completed_at_utc = ?
        WHERE workflow_id = ?
          AND status = 'claimed'
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            WORKFLOW_ID,
        ),
    )
    connection.commit()

    print("Final workflow status:", expected_status)
    print("Database status: completed")
    print("Next nodes:", final_snapshot.next)
    print("CRASH RECOVERY: PASSED")


def main(mode: str):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "configurable": {
            "thread_id": WORKFLOW_ID,
        }
    }

    with (
        SqliteSaver.from_conn_string(
            str(CHECKPOINT_DB)
        ) as checkpointer,
        sqlite3.connect(DECISION_DB) as connection,
    ):
        initialize_decision_database(connection)

        graph = build_graph(checkpointer)

        if mode == "start":
            start_workflow(graph, config, connection)

        elif mode == "claim":
            claim_decision(connection, graph, config)

        elif mode == "recover":
            recover_workflow(graph, config, connection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "claim", "recover"],
    )

    args = parser.parse_args()
    main(args.mode)
