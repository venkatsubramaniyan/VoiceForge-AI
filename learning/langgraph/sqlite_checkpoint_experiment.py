
import argparse
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


DB_PATH = Path("learning/langgraph/checkpoints.db")
THREAD_ID = "claim-escalation-demo-101"


class WorkflowState(TypedDict):
    customer_id: str
    issue: str
    status: str


def prepare_escalation(state: WorkflowState) -> dict:
    print("NODE: prepare_escalation")
    return {"status": "awaiting_supervisor_review"}


def build_graph(checkpointer: SqliteSaver):
    builder = StateGraph(WorkflowState)

    builder.add_node("prepare_escalation", prepare_escalation)

    builder.add_edge(START, "prepare_escalation")
    builder.add_edge("prepare_escalation", END)

    return builder.compile(checkpointer=checkpointer)


def main(mode: str) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    config = {
        "configurable": {
            "thread_id": THREAD_ID,
        }
    }

    # Manages the SQLite connection and allows LangGraph's
    # checkpoint execution threads to use it safely.
    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_graph(checkpointer)

        if mode == "save":
            print("\n--- EXECUTION 1: SAVE WORKFLOW ---")

            result = graph.invoke(
                {
                    "customer_id": "customer_a",
                    "issue": "Claim pending for 20 days",
                    "status": "new",
                },
                config=config,
            )

            print("Final state:", result)
            print("Checkpoint saved to:", DB_PATH)

        elif mode == "restore":
            print("\n--- EXECUTION 2: RESTORE WORKFLOW ---")

            snapshot = graph.get_state(config)

            if not snapshot.values:
                raise RuntimeError(
                    "No checkpoint found. Run save first."
                )

            print("Restored state:", snapshot.values)
            print("Next nodes:", snapshot.next)

            assert (
                snapshot.values["status"]
                == "awaiting_supervisor_review"
            )

            print("PERSISTENT CHECKPOINT RESTORATION: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["save", "restore"],
    )

    args = parser.parse_args()
    main(args.mode)
