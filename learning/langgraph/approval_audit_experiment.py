
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt


DATA_DIR = Path("learning/langgraph")
CHECKPOINT_DB = DATA_DIR / "approval_audit_checkpoints.db"
AUDIT_DB = DATA_DIR / "approval_audit.db"


@dataclass(frozen=True)
class TestIdentity:
    user_id: str
    roles: frozenset[str]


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
        "message": "Supervisor approval required",
        "issue": state["issue"],
    })

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid approval decision")

    return {"decision": decision}


def finish_approval(state: ApprovalState) -> dict:
    print("NODE: finish_approval")

    return {
        "status": (
            "approved"
            if state["decision"] == "approve"
            else "rejected"
        )
    }


def build_graph(checkpointer: SqliteSaver):
    builder = StateGraph(ApprovalState)

    builder.add_node("prepare_request", prepare_request)
    builder.add_node("request_approval", request_approval)
    builder.add_node("finish_approval", finish_approval)

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "request_approval")
    builder.add_edge("request_approval", "finish_approval")
    builder.add_edge("finish_approval", END)

    return builder.compile(checkpointer=checkpointer)


def initialize_audit_database(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS approval_audit (
            event_id TEXT PRIMARY KEY,
            workflow_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            decision TEXT NOT NULL,
            outcome TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL
        )
    """)

    connection.commit()


def record_audit(
    connection,
    workflow_id,
    identity,
    decision,
    outcome,
):
    connection.execute(
        """
        INSERT INTO approval_audit (
            event_id,
            workflow_id,
            actor_id,
            decision,
            outcome,
            timestamp_utc
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid4()),
            workflow_id,
            identity.user_id,
            decision,
            outcome,
            datetime.now(timezone.utc).isoformat(),
        ),
    )

    connection.commit()


def submit_decision(
    graph,
    config,
    audit_connection,
    identity,
    decision,
):
    workflow_id = config["configurable"]["thread_id"]

    if "claims_supervisor" not in identity.roles:
        record_audit(
            audit_connection,
            workflow_id,
            identity,
            decision,
            "access_denied",
        )
        raise PermissionError("Supervisor role required")

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid decision")

    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise RuntimeError("Workflow not found")

    if not any(task.interrupts for task in snapshot.tasks):
        record_audit(
            audit_connection,
            workflow_id,
            identity,
            decision,
            "duplicate_rejected",
        )
        raise RuntimeError("Workflow already completed")

    result = graph.invoke(
        Command(resume=decision),
        config=config,
    )

    expected_status = (
        "approved" if decision == "approve"
        else "rejected"
    )

    if result["status"] != expected_status:
        raise RuntimeError("Unexpected workflow outcome")

    record_audit(
        audit_connection,
        workflow_id,
        identity,
        decision,
        result["status"],
    )

    return result


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Fresh unique thread for each experiment.
    workflow_id = f"approval-demo-{uuid4().hex}"
    config = {"configurable": {"thread_id": workflow_id}}

    customer = TestIdentity(
        "customer_101",
        frozenset({"customer"}),
    )

    supervisor_a = TestIdentity(
        "supervisor_a",
        frozenset({"claims_supervisor"}),
    )

    supervisor_b = TestIdentity(
        "supervisor_b",
        frozenset({"claims_supervisor"}),
    )

    with (
        SqliteSaver.from_conn_string(
            str(CHECKPOINT_DB)
        ) as checkpointer,
        sqlite3.connect(AUDIT_DB) as audit_connection,
    ):
        initialize_audit_database(audit_connection)
        graph = build_graph(checkpointer)

        print("\n--- START WORKFLOW ---")

        graph.invoke(
            {
                "customer_id": "customer_101",
                "issue": "Claim pending for 20 days",
                "status": "new",
                "decision": "",
            },
            config=config,
        )

        assert any(
            task.interrupts
            for task in graph.get_state(config).tasks
        )

        print("\n--- CUSTOMER ATTEMPTS APPROVAL ---")

        try:
            submit_decision(
                graph,
                config,
                audit_connection,
                customer,
                "approve",
            )
        except PermissionError as error:
            print("ACCESS DENIED:", error)

        assert any(
            task.interrupts
            for task in graph.get_state(config).tasks
        )

        print("\n--- SUPERVISOR A APPROVES ---")

        result = submit_decision(
            graph,
            config,
            audit_connection,
            supervisor_a,
            "approve",
        )

        print("Status:", result["status"])
        assert result["status"] == "approved"

        print("\n--- SUPERVISOR B TRIES AGAIN ---")

        try:
            submit_decision(
                graph,
                config,
                audit_connection,
                supervisor_b,
                "approve",
            )
        except RuntimeError as error:
            print("DUPLICATE REJECTED:", error)

        assert graph.get_state(config).next == ()

        print("\n--- PERSISTED AUDIT EVENTS ---")

        rows = audit_connection.execute(
            """
            SELECT actor_id, decision, outcome
            FROM approval_audit
            WHERE workflow_id = ?
            ORDER BY rowid
            """,
            (workflow_id,),
        ).fetchall()

        for row in rows:
            print(row)

        assert [row[2] for row in rows] == [
            "access_denied",
            "approved",
            "duplicate_rejected",
        ]

        print("\nAPPROVAL AUDIT EXPERIMENT: PASSED")


if __name__ == "__main__":
    main()
